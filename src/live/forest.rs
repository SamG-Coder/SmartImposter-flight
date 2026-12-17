//! The forest that grows ahead of the camera. Every frame it looks which trees are in reach and how finely each has to
//! be seen, has all cores grow what is missing, and lets the graphics card build real geometry from it. Trees that
//! fall behind make room for the next ones.

use super::bake::{pack, packed_size, Detail, TreeRecord};
use super::geometry::{Builder, Job, Part};
use super::land::{Land, Place, CELL};
use super::pictures::Pictures;
use super::pool::{Arena, Pool, Span, Spans};
use super::treegen::{Grower, Recipe};
use crate::accel::{create_accel_in, make_instance};
use crate::gpu::{Buffer, Gpu};
use crate::world::World;
use anyhow::Result;
use ash::vk;
use glam::{Vec2, Vec3, Vec3Swizzles};
use gpu_allocator::MemoryLocation;
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Places for trees on the graphics card. Instances name them with 24 bits.
const RECORDS: usize = 1 << 16;
/// Trees that are grown or wait for it at the same time: what all cores finish in a few frames.
const GROWING: usize = 640;
/// Per frame at most so many trees are built, with so many triangles, so that no frame takes long.
const BUILDS: usize = 384;
const TRIANGLES: u32 = 2_400_000;
const MB: u64 = 1 << 20;

type Key = ((i32, i32), u16);

#[derive(Clone)]
pub struct Settings {
    /// Real trees stand up to here (m).
    pub reach: f32,
    /// Leaves are thinned out as soon as one covers less than so many pixels.
    pub leaf_pixels: f32,
    pub picture_size: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { reach: 700.0, leaf_pixels: 1.5, picture_size: 512 }
    }
}

/// What the workers are asked for, and what they bring back.
struct Task {
    key: Key,
    place: Place,
    detail: Detail,
}
struct Grown {
    key: Key,
    detail: Detail,
    /// Nothing if there was no memory for it.
    tree: Option<(Span, TreeRecord)>,
}

struct Growers {
    queue: Arc<(Mutex<(Vec<Task>, bool)>, Condvar)>,
    done: Receiver<Grown>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

/// Skeletons lie in memory of the graphics card that the processor can write. Workers write there directly.
#[derive(Clone)]
struct Skeletons {
    spans: Arc<Mutex<Spans>>,
    memory: *mut u8,
    address: u64,
}
unsafe impl Send for Skeletons {}

impl Growers {
    fn new(land: &Arc<Land>, skeletons: &Skeletons) -> Self {
        let queue = Arc::new((Mutex::new((Vec::<Task>::new(), false)), Condvar::new()));
        let (send, done) = std::sync::mpsc::channel();
        // Two threads of the processor are left for the picture.
        let count = std::thread::available_parallelism().map_or(8, |n| n.get()).saturating_sub(2).max(1);
        let threads = (0..count)
            .map(|_| {
                let (queue, send, land, skeletons) = (queue.clone(), send.clone(), land.clone(), skeletons.clone());
                std::thread::spawn(move || grow_all(&queue, &send, &land, &skeletons))
            })
            .collect();
        Self { queue, done, threads }
    }
}

fn grow_all(queue: &(Mutex<(Vec<Task>, bool)>, Condvar), send: &Sender<Grown>, land: &Land, skeletons: &Skeletons) {
    let skeletons = skeletons.clone();
    let mut grower = Grower::new().expect("no memory for a skeleton");
    let mut recipes: HashMap<u16, Recipe> = HashMap::new();
    loop {
        let task = {
            let mut held = queue.0.lock().unwrap();
            loop {
                if held.1 {
                    return;
                }
                match held.0.pop() {
                    Some(task) => break task,
                    None => held = queue.1.wait(held).unwrap(),
                }
            }
        };
        let place = &task.place;
        let recipe = recipes.entry(place.species).or_insert_with(|| Recipe::new(&land.species[place.species as usize]).expect("a known kind"));
        let grown = (recipe.set(c"seed", (place.seed & 0xF_FFFF) as f64))
            .and_then(|_| recipe.set(c"height", place.height as f64))
            .and_then(|_| grower.grow(recipe))
            .expect("every kind of tree grows");
        let size = packed_size(&grown, task.detail);
        let span = skeletons.spans.lock().unwrap().take(size as u64);
        let tree = span.map(|span| {
            let to = unsafe { std::slice::from_raw_parts_mut(skeletons.memory.add(span.offset as usize), size) };
            (span, pack(&grown, place.species as u32, task.detail, to).at(skeletons.address + span.offset))
        });
        if send.send(Grown { key: task.key, detail: task.detail, tree }).is_err() {
            return;
        }
    }
}

/// Something that rays meet, and its memory.
struct Shape {
    raw: vk::AccelerationStructureKHR,
    address: u64,
    span: Span,
}

/// A tree as it stands on the graphics card.
struct Standing {
    detail: Detail,
    record: u32,
    skeleton: Span,
    shapes: [Option<Shape>; 2],
}

struct Tree {
    place: Place,
    now: Option<Standing>,
    /// What has been asked for.
    coming: Option<Detail>,
}

/// Built in the last frame. Now its true size is known, and it moves to where it stays.
struct Building {
    key: Key,
    standing: Standing,
    rough: [Option<vk::AccelerationStructureKHR>; 2],
}

#[derive(Default, Clone, Copy)]
pub struct Counts {
    /// Since the start.
    pub grown: u64,
    /// New to the picture since the start: not counting those that were there with other detail.
    pub new: u64,
    pub standing: usize,
    pub waiting: usize,
    pub triangles: u64,
    pub round_pieces: u64,
    pub skeleton_bytes: u64,
    pub shape_bytes: u64,
    /// Frames in which trees had to wait for memory.
    pub short_of_memory: u64,
}

pub struct Forest {
    pub land: Arc<Land>,
    pub settings: Settings,
    pub pictures: Pictures,
    pub records: Buffer,
    free: Vec<u32>,
    builder: Builder,
    skeletons: Pool,
    skeleton_spans: Arc<Mutex<Spans>>,
    shapes: Pool,
    rough: [Arena; 2],
    scratch: Arena,
    corners: Arena,
    queries: vk::QueryPool,
    growers: Growers,
    cells: HashMap<(i32, i32), Vec<Tree>>,
    growing: usize,
    ready: Vec<Grown>,
    building: Vec<Building>,
    /// For this frame's commands.
    jobs: Vec<Job>,
    copies: Vec<(vk::AccelerationStructureKHR, vk::AccelerationStructureKHR)>,
    /// No longer needed once the frame that is being drawn is done.
    leaving: Vec<Standing>,
    spent: Vec<vk::AccelerationStructureKHR>,
    frame: usize,
    pub instances: Vec<vk::AccelerationStructureInstanceKHR>,
    pub counts: Counts,
    kinds: Vec<bool>,
}

impl Forest {
    pub fn new(gpu: &Gpu, settings: Settings) -> Result<Self> {
        anyhow::ensure!(gpu.round_limbs, "living trees need a card that meets round limbs in hardware (VK_NV_ray_tracing_linear_swept_spheres)");
        let land = Arc::new(Land::new()?);
        let start = Instant::now();
        let pictures = Pictures::new(gpu, &land.species, settings.picture_size)?;
        println!(
            "Living forest: {} woods of {} kinds of trees. Bark and leaves painted in {:.1} s, {} texels wide",
            land.woods.len(),
            land.species.len(),
            start.elapsed().as_secs_f32(),
            pictures.size
        );
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let input = storage | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let shape = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let mut skeletons = Pool::new(gpu, 3072 * MB, input, MemoryLocation::CpuToGpu, "live skeletons")?;
        let skeleton_spans = Arc::new(Mutex::new(Spans::new(3072 * MB)));
        let access = Skeletons { spans: skeleton_spans.clone(), memory: skeletons.buffer.mapped().as_mut_ptr(), address: skeletons.buffer.addr };
        let mut builder = Builder::new(gpu)?;
        builder.flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
        let queries = unsafe {
            let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(2 * BUILDS as u32);
            gpu.device.create_query_pool(&info, None)?
        };
        Ok(Self {
            growers: Growers::new(&land, &access),
            kinds: vec![false; land.species.len()],
            land,
            settings,
            pictures,
            records: gpu.create_buffer((RECORDS * std::mem::size_of::<TreeRecord>()) as u64, storage, MemoryLocation::CpuToGpu, "live records")?,
            free: (0..RECORDS as u32).rev().collect(),
            builder,
            skeletons,
            skeleton_spans,
            shapes: Pool::new(gpu, 4000 * MB, shape, MemoryLocation::GpuOnly, "live shapes")?,
            rough: [Arena::new(gpu, 384 * MB, shape, "live rough shapes")?, Arena::new(gpu, 384 * MB, shape, "live rough shapes")?],
            scratch: Arena::new(gpu, 384 * MB, storage, "live build scratch")?,
            corners: Arena::new(gpu, 160 * MB, input, "live leaf corners")?,
            queries,
            cells: HashMap::new(),
            growing: 0,
            ready: Vec::new(),
            building: Vec::new(),
            jobs: Vec::new(),
            copies: Vec::new(),
            leaving: Vec::new(),
            spent: Vec::new(),
            frame: 0,
            instances: Vec::new(),
            counts: Counts::default(),
        })
    }

    /// How finely a tree has to be seen from here. `pixel`: how wide one is at a metre.
    fn detail(&self, distance: f32, pixel: f32) -> Detail {
        let width = distance * pixel;
        const LEAF: f32 = 0.2; // a middling leaf (m)
        let step = (self.settings.leaf_pixels * width / LEAF).powi(2).max(1.0);
        let leaf_step = 1u32 << (step.log2().floor() as u32).min(5);
        Detail { leaf_step, columns: if distance < 60.0 { 3 } else { 2 }, thinnest: if leaf_step == 1 && distance < 60.0 { 0.0 } else { width * 0.12 } }
    }

    /// While the last frame is still being drawn: which trees are needed, and which are not any more.
    pub fn prepare(&mut self, world: &World, eye: Vec3, forward: Vec3, pixel: f32) {
        let reach = self.settings.reach;
        let look = forward.xz().normalize_or(Vec2::NEG_Y);
        // Trees to both sides of the picture stay a while. Close ones stand all around: they cast shadows.
        let in_sight = |middle: Vec2, slack: f32| {
            let to = middle - eye.xz();
            let d = to.length();
            let near = 110.0 + slack;
            d < near || (d < reach + CELL + slack && to.dot(look) > (0.6 - slack * 0.002) * d - CELL)
        };
        let middle = |c: (i32, i32)| Vec2::new(c.0 as f32 + 0.5, c.1 as f32 + 0.5) * CELL;

        let gone: Vec<_> = self.cells.keys().copied().filter(|&c| !in_sight(middle(c), 60.0)).collect();
        for cell in gone {
            self.leaving.extend(self.cells.remove(&cell).unwrap().into_iter().filter_map(|tree| tree.now));
        }
        let ground = |x: f32, z: f32| {
            let y = world.height_at(x, z);
            let slope = (world.height_at(x + 2.0, z) - world.height_at(x - 2.0, z)).hypot(world.height_at(x, z + 2.0) - world.height_at(x, z - 2.0)) / 4.0;
            (slope < 0.75 && world.surface_at(x, z) - y < 0.02).then_some(y)
        };
        let home = (eye.xz() / CELL).floor();
        let n = (reach / CELL).ceil() as i32 + 1;
        for z in -n..=n {
            for x in -n..=n {
                let cell = (home.x as i32 + x, home.y as i32 + z);
                if !self.cells.contains_key(&cell) && in_sight(middle(cell), 0.0) {
                    let trees = self.land.plant(cell, &ground).into_iter().map(|place| Tree { place, now: None, coming: None }).collect();
                    self.cells.insert(cell, trees);
                }
            }
        }

        // What is missing, the closest first.
        let mut wanted = Vec::new();
        for (&cell, trees) in &self.cells {
            for (i, tree) in trees.iter().enumerate() {
                let distance = (tree.place.foot + Vec3::Y * tree.place.height * 0.5).distance(eye);
                if distance > reach || tree.coming.is_some() {
                    continue;
                }
                let detail = self.detail(distance, pixel);
                let urgency = match &tree.now {
                    None => distance,
                    Some(now) => {
                        // Back to fewer leaves only once that saves a lot.
                        let (has, needs) = (now.detail.leaf_step, detail.leaf_step);
                        if has == needs && now.detail.columns >= detail.columns || has < needs && has * 4 > needs {
                            continue;
                        }
                        if has > needs { distance * 1.2 } else { distance + reach }
                    }
                };
                wanted.push((urgency, (cell, i as u16), detail));
            }
        }
        self.counts.waiting = wanted.len();
        let room = GROWING.saturating_sub(self.growing);
        if wanted.len() > room && room > 0 {
            wanted.select_nth_unstable_by(room - 1, |a, b| a.0.total_cmp(&b.0));
        }
        wanted.truncate(room);
        wanted.sort_unstable_by(|a, b| b.0.total_cmp(&a.0)); // workers take from the end
        if !wanted.is_empty() {
            let mut queue = self.growers.queue.0.lock().unwrap();
            let before = std::mem::take(&mut queue.0);
            for (_, key, detail) in wanted {
                let tree = &mut self.cells.get_mut(&key.0).unwrap()[key.1 as usize];
                tree.coming = Some(detail);
                queue.0.push(Task { key, place: tree.place, detail });
                self.growing += 1;
            }
            queue.0.extend(before);
            drop(queue);
            self.growers.queue.1.notify_all();
        }
    }

    fn remove(&mut self, gpu: &Gpu, standing: Standing) {
        self.free.push(standing.record);
        self.skeleton_spans.lock().unwrap().give(standing.skeleton);
        for shape in standing.shapes.into_iter().flatten() {
            unsafe { gpu.accel_fn.destroy_acceleration_structure(shape.raw, None) };
            self.shapes.spans.give(shape.span);
        }
    }

    /// Once the last frame has been drawn: moves what it built to where it stays, and takes in what has been grown.
    pub fn update(&mut self, gpu: &Gpu) -> Result<()> {
        self.copies.clear();
        self.jobs.clear();
        for raw in self.spent.drain(..) {
            unsafe { gpu.accel_fn.destroy_acceleration_structure(raw, None) };
        }
        for standing in std::mem::take(&mut self.leaving) {
            self.remove(gpu, standing);
        }
        // --- What the last frame built
        let building = std::mem::take(&mut self.building);
        let mut sizes = vec![0u64; building.len() * 2];
        if !building.is_empty() {
            unsafe { gpu.device.get_query_pool_results(self.queries, 0, &mut sizes, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
        }
        for (i, mut b) in building.into_iter().enumerate() {
            self.spent.extend(b.rough.iter().flatten());
            let mut fits = true;
            for (k, rough) in b.rough.iter().enumerate() {
                let Some(rough) = *rough else { continue };
                match self.shapes.spans.take(sizes[2 * i + k]) {
                    Some(span) => {
                        let (raw, address) = create_accel_in(gpu, self.shapes.buffer.raw, span.offset, sizes[2 * i + k], vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)?;
                        self.copies.push((rough, raw));
                        b.standing.shapes[k] = Some(Shape { raw, address, span });
                    }
                    None => fits = false,
                }
            }
            let tree = self.cells.get_mut(&b.key.0).map(|trees| &mut trees[b.key.1 as usize]);
            match tree {
                Some(tree) if fits => {
                    tree.coming = None;
                    if tree.now.is_none() {
                        self.counts.new += 1;
                        self.kinds[tree.place.species as usize] = true;
                    }
                    if let Some(old) = tree.now.replace(b.standing) {
                        self.remove(gpu, old);
                    }
                }
                tree => {
                    if let Some(tree) = tree {
                        tree.coming = None;
                        self.counts.short_of_memory += 1;
                    }
                    self.copies.retain(|c| !b.standing.shapes.iter().flatten().any(|s| s.raw == c.1));
                    self.remove(gpu, b.standing);
                }
            }
        }
        self.frame += 1;

        // --- What has been grown
        while let Ok(grown) = self.growers.done.try_recv() {
            self.growing -= 1;
            self.counts.grown += 1;
            self.ready.push(grown);
        }
        let side = self.frame & 1;
        self.rough[side].clear();
        self.scratch.clear();
        self.corners.clear();
        let mut triangles = 0;
        let mut rest = Vec::new();
        for grown in std::mem::take(&mut self.ready) {
            let Some((skeleton, tree)) = grown.tree else {
                self.counts.short_of_memory += 1;
                if let Some(trees) = self.cells.get_mut(&grown.key.0) {
                    trees[grown.key.1 as usize].coming = None;
                }
                continue;
            };
            if !self.cells.contains_key(&grown.key.0) {
                self.skeleton_spans.lock().unwrap().give(skeleton); // the camera has moved on
                continue;
            }
            let parts = [Part::Limbs, Part::Leaves];
            let more = Part::Leaves.count(&tree);
            let sizes = parts.map(|p| if p.count(&tree) > 0 { self.builder.sizes(gpu, &tree, p) } else { (0, 0) });
            let fits = self.building.len() < BUILDS
                && (triangles == 0 || triangles + more <= TRIANGLES)
                && sizes.iter().map(|s| s.0 + 512).sum::<u64>() <= self.rough[side].left()
                && sizes.iter().map(|s| s.1 + 512).sum::<u64>() <= self.scratch.left()
                && Part::Leaves.bytes(&tree) + 512 <= self.corners.left()
                && !self.free.is_empty();
            if !fits {
                rest.push(Grown { key: grown.key, detail: grown.detail, tree: Some((skeleton, tree)) });
                continue;
            }
            triangles += more;
            let record = self.free.pop().unwrap();
            let at = record as usize * std::mem::size_of::<TreeRecord>();
            super::bake::fill(&mut self.records, at, bytemuck::bytes_of(&tree));
            let mut rough = [None; 2];
            for (k, part) in parts.into_iter().enumerate() {
                if part.count(&tree) == 0 {
                    continue;
                }
                let place = self.rough[side].take(sizes[k].0).unwrap() - self.rough[side].buffer.addr;
                let (into, _) = create_accel_in(gpu, self.rough[side].buffer.raw, place, sizes[k].0, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)?;
                rough[k] = Some(into);
                let corners = if part == Part::Leaves { self.corners.take(part.bytes(&tree)).unwrap() } else { 0 };
                self.jobs.push(Job { number: record, tree, part, corners, scratch: self.scratch.take(sizes[k].1).unwrap(), into });
            }
            self.building.push(Building { key: grown.key, standing: Standing { detail: grown.detail, record, skeleton, shapes: [None, None] }, rough });
        }
        self.ready = rest;

        // --- What rays can meet now
        self.instances.clear();
        self.counts.standing = 0;
        self.counts.triangles = 0;
        self.counts.round_pieces = 0;
        let flags = vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE;
        for trees in self.cells.values() {
            for tree in trees {
                let Some(now) = &tree.now else { continue };
                self.counts.standing += 1;
                let m = glam::Affine3A::from_translation(tree.place.foot);
                for (shape, hit) in now.shapes.iter().zip([super::HIT_LIMB, super::HIT_LEAF]) {
                    if let Some(shape) = shape {
                        self.instances.push(make_instance(&m, now.record, 1, hit, flags, shape.address));
                    }
                }
            }
        }
        self.counts.skeleton_bytes = self.skeleton_spans.lock().unwrap().used;
        self.counts.shape_bytes = self.shapes.spans.used;
        Ok(())
    }

    /// Before rays are traced: builds new trees, and moves the last ones together.
    pub fn record(&mut self, gpu: &Gpu, cb: vk::CommandBuffer) {
        let d = &gpu.device;
        let build = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        let (read, write) = (vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR, vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR);
        for &(src, dst) in &self.copies {
            let info = vk::CopyAccelerationStructureInfoKHR::default().src(src).dst(dst).mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
            unsafe { gpu.accel_fn.cmd_copy_acceleration_structure(cb, &info) };
        }
        if !self.jobs.is_empty() {
            self.builder.record_cards(gpu, cb, self.records.addr, &self.jobs);
            self.builder.record_builds(gpu, cb, &self.jobs);
        }
        gpu.memory_barrier(cb, build, write, build | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR, read | write);
        unsafe { d.cmd_reset_query_pool(cb, self.queries, 0, 2 * BUILDS as u32) };
        for (i, b) in self.building.iter().enumerate() {
            for k in 0..2 {
                // (a tree without leaves has only one: its query is answered by the other)
                let shape = b.rough[k].or(b.rough[1 - k]).expect("a tree has something");
                unsafe {
                    gpu.accel_fn.cmd_write_acceleration_structures_properties(
                        cb,
                        &[shape],
                        vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                        self.queries,
                        (2 * i + k) as u32,
                    )
                };
            }
        }
    }

    /// Of the kinds of trees, how many have been seen.
    pub fn kinds_seen(&self) -> usize {
        self.kinds.iter().filter(|&&k| k).count()
    }

    /// Nothing is missing within reach.
    pub fn is_complete(&self) -> bool {
        self.growing == 0 && self.ready.is_empty() && self.building.is_empty() && self.counts.waiting == 0
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        self.growers.queue.0.lock().unwrap().1 = true;
        self.growers.queue.1.notify_all();
        for t in self.growers.threads.drain(..) {
            let _ = t.join();
        }
        self.pictures.destroy(gpu);
        self.builder.destroy(gpu);
        unsafe { gpu.device.destroy_query_pool(self.queries, None) };
        for b in [&mut self.records, &mut self.skeletons.buffer, &mut self.shapes.buffer, &mut self.scratch.buffer, &mut self.corners.buffer] {
            gpu.destroy_buffer(b);
        }
        for r in &mut self.rough {
            gpu.destroy_buffer(&mut r.buffer);
        }
    }
}
