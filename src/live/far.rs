//! Trees beyond the reach of real ones, to the horizon: Smart Imposters, as the renderer draws its own forests. Each is
//! a plant record in a cluster of boxes, marched by impostor.rint in the atlas of its kind, which bake.rgen has traced
//! from a tree that TreeGen grows for it (renderer.rs bake_living). It stands where its real tree will grow, as large
//! and in the same tint, and is left out while that one stands.

use super::land::{mix, Land, CELL};
use super::looks::Look;
use super::merge::{Detail, Dress, Merge, TreeRecord};
use super::pool::{fill, Arena, Pool, Span, Spans};
use super::treegen::{Grower, Recipe};
use crate::accel::{aabb_geometry, blas_sizes, cmd_build_blas, create_accel_in};
use crate::gpu::{Buffer, Gpu};
use crate::renderer::PlantRecGpu;
use anyhow::Result;
use ash::vk;
use glam::{Mat3, Vec2, Vec3, Vec3Swizzles};
use gpu_allocator::MemoryLocation;
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};

type Cell = (i32, i32);

/// A cluster holds the trees of 8 by 8 squares of land.
const SIDE: i32 = 8;
const FAR_CELL: f32 = CELL * SIDE as f32;
/// Far trees stand up to here (m).
pub const HORIZON: f32 = 12_000.0;
/// So many trees fit on the card.
const MOST: u64 = 3 << 20;
/// Clusters that are built again in a frame, because real trees came or went in them.
const REBUILDS: usize = 40;
const RECORD: usize = std::mem::size_of::<PlantRecGpu>();

/// The tree of a kind that its impostor is baked from: as tall as the kind grows, in its natural colour.
pub struct Specimen {
    pub name: String,
    pub bytes: Vec<u8>,
    pub record: TreeRecord,
    pub low: Vec3,
    pub high: Vec3,
    /// How far it reaches from its upright axis through the middle of its box (m).
    pub across: f32,
    pub trans: [f32; 3],
}

/// One of every kind of tree.
pub fn specimens(land: &Land, looks: &[Look]) -> Result<Vec<Specimen>> {
    super::bench::on_all_cores(
        land.tree_kinds,
        || Grower::new().expect("no memory for a skeleton"),
        |grower, i| -> Result<Specimen> {
            let mut recipe = Recipe::new(&land.species[i])?;
            recipe.set(c"seed", (i * 7 + 1) as f64)?;
            let tree = grower.grow(&recipe)?;
            let mut merge = Merge::default();
            merge.clear(Detail::FULL);
            merge.add(&tree, tree.bark, Vec3::ZERO, Dress { pictures: i as u32, look: looks[i], seed: 0 }, Detail::FULL);
            let mut bytes = vec![0; merge.sizes().0];
            let record = merge.write(&mut bytes, &mut []);
            let (low, high) = (Vec3::from(tree.foliage.box_min), Vec3::from(tree.foliage.box_max));
            let axis = ((low + high) * 0.5).xz();
            let reach = |at: &[f32; 3], around: f32| Vec2::new(at[0], at[2]).distance(axis) + around;
            let across = tree.points.iter().map(|p| reach(&p.at, p.radius)).fold(0.0, f32::max) + tree.foliage.length;
            let across = tree.leaves.iter().map(|l| reach(&l.base, l.length + l.half_width)).fold(across, f32::max);
            Ok(Specimen { name: land.species[i].clone(), bytes, record, low, high, across, trans: looks[i].trans })
        },
    )
    .into_iter()
    .collect()
}

/// What a worker brings back for a cluster: its trees, their boxes, and which square holds which of them.
struct Planted {
    cell: Cell,
    trees: Vec<PlantRecGpu>,
    boxes: Vec<[f32; 6]>,
    squares: Vec<(Cell, u32, u32)>,
}

struct Cluster {
    span: Span,
    boxes: Vec<[f32; 6]>,
    squares: Vec<(Cell, u32, u32)>,
    shape: (vk::AccelerationStructureKHR, u64, Span),
    scratch: u64,
    /// How many of its trees are real now. None of them is in what rays meet, once it is built again.
    real: u32,
    is_stale: bool,
}

pub struct Far {
    /// Plant records and their states, as the renderer's shaders read them (bindings 23 and 24).
    pub plants: Buffer,
    pub states: Buffer,
    boxes: Buffer,
    spans: Spans,
    shapes: Pool,
    scratch: Arena,
    /// None: asked for.
    clusters: HashMap<Cell, Option<Cluster>>,
    /// The cluster that holds a square, and the square's place in its list.
    squares: HashMap<Cell, (Cell, usize)>,
    ask: Sender<Cell>,
    planted: Receiver<Planted>,
    asked: usize,
    builds: Vec<Cell>,
    leaving: Vec<Cluster>,
    pub instances: Vec<vk::AccelerationStructureInstanceKHR>,
    /// Trees that are drawn as impostors now.
    pub count: u64,
    /// Squares whose far trees came this frame.
    pub fresh: Vec<Cell>,
}

impl Far {
    pub fn new(gpu: &Gpu, land: &Arc<Land>, specimens: &[Specimen], looks: &Arc<Vec<Look>>) -> Result<Self> {
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let input = storage | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let (ask, asked_for) = std::sync::mpsc::channel::<Cell>();
        let (send, planted) = std::sync::mpsc::channel();
        let asked_for = Arc::new(Mutex::new(asked_for));
        let sizes: Arc<Vec<(Vec3, Vec3, f32)>> = Arc::new(specimens.iter().map(|s| (s.low, s.high, s.across)).collect());
        for _ in 0..3 {
            let (asked_for, send, land, sizes, looks) = (asked_for.clone(), send.clone(), land.clone(), sizes.clone(), looks.clone());
            std::thread::spawn(move || {
                super::forest::give_way();
                loop {
                    let Ok(cell) = asked_for.lock().unwrap().recv() else { return };
                    if send.send(plant(&land, &sizes, &looks, cell)).is_err() {
                        return;
                    }
                }
            });
        }
        Ok(Self {
            plants: gpu.create_buffer(MOST * RECORD as u64, storage, MemoryLocation::CpuToGpu, "far plants")?,
            states: gpu.create_buffer(MOST * 4, storage, MemoryLocation::CpuToGpu, "far plant states")?,
            boxes: gpu.create_buffer(MOST * 24, input, MemoryLocation::CpuToGpu, "far boxes")?,
            spans: Spans::new(MOST),
            shapes: Pool::new(gpu, 420 << 20, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, MemoryLocation::GpuOnly, "far shapes")?,
            scratch: Arena::new(gpu, 64 << 20, storage, "far scratch")?,
            clusters: HashMap::new(),
            squares: HashMap::new(),
            ask,
            planted,
            asked: 0,
            builds: Vec::new(),
            leaving: Vec::new(),
            instances: Vec::new(),
            count: 0,
            fresh: Vec::new(),
        })
    }

    /// Nothing has been asked for that is not there.
    pub fn is_complete(&self) -> bool {
        self.asked == 0
    }

    /// While the last frame is drawn: clusters that are needed, and those that are not any more.
    pub fn prepare(&mut self, eye: Vec3, forward: Vec3) {
        let look = forward.xz().normalize_or(Vec2::NEG_Y);
        let in_sight = |c: Cell, slack: f32| {
            let to = (Vec2::new(c.0 as f32, c.1 as f32) + 0.5) * FAR_CELL - eye.xz();
            let d = to.length();
            d < 700.0 + slack || (d < HORIZON + slack && to.dot(look) > 0.55 * d - FAR_CELL - slack)
        };
        let gone: Vec<_> = self.clusters.iter().filter(|(c, held)| held.is_some() && !in_sight(**c, 400.0)).map(|(c, _)| *c).collect();
        for c in gone {
            self.leaving.extend(self.clusters.remove(&c).unwrap());
        }
        let room = 128usize.saturating_sub(self.asked);
        if room == 0 {
            return;
        }
        let home = (eye.xz() / FAR_CELL).floor();
        let n = (HORIZON / FAR_CELL).ceil() as i32 + 1;
        let mut wanted = Vec::new();
        for z in -n..=n {
            for x in -n..=n {
                let c = (home.x as i32 + x, home.y as i32 + z);
                if in_sight(c, 0.0) && !self.clusters.contains_key(&c) {
                    wanted.push((x * x + z * z, c));
                }
            }
        }
        wanted.sort_unstable();
        for (_, c) in wanted.into_iter().take(room) {
            self.clusters.insert(c, None);
            let _ = self.ask.send(c);
            self.asked += 1;
        }
    }

    /// Once the last frame has been drawn: takes in what has been planted, and gives back what is gone.
    pub fn update(&mut self, gpu: &Gpu) -> Result<()> {
        for cluster in std::mem::take(&mut self.leaving) {
            for (square, _, _) in &cluster.squares {
                self.squares.remove(square);
            }
            self.spans.give(cluster.span);
            unsafe { gpu.accel_fn.destroy_acceleration_structure(cluster.shape.0, None) };
            self.shapes.spans.give(cluster.shape.2);
        }
        self.builds.clear();
        self.scratch.clear();
        self.fresh.clear();
        while let Ok(p) = self.planted.try_recv() {
            self.asked -= 1;
            let count = p.trees.len() as u32;
            if count == 0 {
                continue; // (it stays asked for: nothing grows there)
            }
            let geometry = aabb_geometry(self.boxes.addr);
            let (size, scratch) = blas_sizes(gpu, &geometry, count);
            let (Some(span), Some(shape)) = (self.spans.take(count as u64), self.shapes.spans.take(size)) else {
                anyhow::bail!("no room for more far trees");
            };
            let first = span.offset as usize;
            fill(&mut self.plants, first * RECORD, bytemuck::cast_slice(&p.trees));
            fill(&mut self.states, first * 4, &vec![0; p.trees.len() * 4]);
            fill(&mut self.boxes, first * 24, bytemuck::cast_slice(&p.boxes));
            let (raw, address) = create_accel_in(gpu, self.shapes.buffer.raw, shape.offset, size, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)?;
            for (i, (square, _, _)) in p.squares.iter().enumerate() {
                self.squares.insert(*square, (p.cell, i));
                self.fresh.push(*square);
            }
            let cluster = Cluster { span, boxes: p.boxes, squares: p.squares, shape: (raw, address, shape), scratch, real: 0, is_stale: true };
            self.clusters.insert(p.cell, Some(cluster));
            self.builds.push(p.cell);
        }
        Ok(())
    }

    /// A square's far trees are left out while its real ones stand, and are back once they are gone.
    pub fn show_real(&mut self, square: Cell, is_real: bool) {
        let Some(&(cell, i)) = self.squares.get(&square) else { return };
        let Some(Some(cluster)) = self.clusters.get_mut(&cell) else { return };
        let (_, first, count) = cluster.squares[i];
        if count == 0 {
            return;
        }
        cluster.real = if is_real { cluster.real + count } else { cluster.real - count };
        cluster.is_stale = true;
        let at = cluster.span.offset as usize + first as usize;
        // (rays leave them out at once by their state: 2, only the mesh is drawn)
        fill(&mut self.states, at * 4, bytemuck::cast_slice(&vec![if is_real { 2u32 } else { 0 }; count as usize]));
        let mut boxes = cluster.boxes[first as usize..(first + count) as usize].to_vec();
        if is_real {
            boxes.iter_mut().for_each(|b| b[0] = f32::NAN); // never met
        }
        fill(&mut self.boxes, at * 24, bytemuck::cast_slice(&boxes));
    }

    /// After `show_real` has been told of all changes: what rays can meet, and what has to be built for it.
    pub fn gather(&mut self) {
        let mut stale: Vec<Cell> = self.clusters.iter().filter(|(c, held)| held.as_ref().is_some_and(|k| k.is_stale) && !self.builds.contains(c)).map(|(c, _)| *c).collect();
        stale.truncate(REBUILDS);
        self.builds.extend(stale);
        self.instances.clear();
        self.count = 0;
        for cluster in self.clusters.values().flatten() {
            let count = cluster.boxes.len() as u32;
            if cluster.real < count {
                self.instances.push(crate::renderer::cluster_instance(cluster.span.offset as u32, cluster.shape.1));
                self.count += (count - cluster.real) as u64;
            }
        }
    }

    /// Before rays are traced: builds the clusters that came or changed.
    pub fn record(&mut self, gpu: &Gpu, cb: vk::CommandBuffer) {
        for c in &self.builds {
            let Some(Some(cluster)) = self.clusters.get_mut(c) else { continue };
            let Some(scratch) = self.scratch.take(cluster.scratch) else { break };
            let boxes = aabb_geometry(self.boxes.addr + cluster.span.offset * 24);
            cmd_build_blas(gpu, cb, &boxes, cluster.boxes.len() as u32, cluster.shape.0, scratch);
            cluster.is_stale = false;
        }
    }
}

/// The tint of a plant (shared.glsl treeTint): the same for its real tree and its impostor.
pub fn tint(seed: u32, look: &Look) -> u32 {
    if look.is_tinted { (mix(seed ^ 0x51ed_270b) & 0x1FFF).max(1) } else { 0 }
}

/// The trees of 8 by 8 squares of land, not the bushes, as plant records.
fn plant(land: &Land, sizes: &[(Vec3, Vec3, f32)], looks: &[Look], cell: Cell) -> Planted {
    let mut p = Planted { cell, trees: Vec::new(), boxes: Vec::new(), squares: Vec::new() };
    for k in 0..SIDE * SIDE {
        let square = (cell.0 * SIDE + k % SIDE, cell.1 * SIDE + k / SIDE);
        let first = p.trees.len() as u32;
        for place in land.plant_trees(square) {
            let kind = place.species as u32;
            let (low, high, across) = sizes[kind as usize];
            let turn = Mat3::from_rotation_y(mix(place.seed) as f32 / u32::MAX as f32 * std::f32::consts::TAU);
            let m = turn * place.growth;
            // variant: 8 bits, and 3 more where the globe keeps its thinning (rt.glsl plantVariant)
            let data = (kind & 0xFF) | tint(place.seed, &looks[kind as usize]) << 8 | (kind >> 8) << 25;
            p.trees.push(PlantRecGpu::new(m, place.foot, data));
            let axis = place.foot + m * ((low + high) * 0.5);
            let (r, s) = (across * place.growth + 0.1, place.growth);
            p.boxes.push([axis.x - r, place.foot.y + low.y * s - 0.1, axis.z - r, axis.x + r, place.foot.y + high.y * s + 0.1, axis.z + r]);
        }
        p.squares.push((square, first, p.trees.len() as u32 - first));
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kinds whose skeleton has few leaves for its size (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn bare_kinds() {
        let species = super::super::treegen::tree_species();
        let mut grower = Grower::new().unwrap();
        let mut rows = Vec::new();
        for name in &species {
            let recipe = Recipe::new(name).unwrap();
            let tree = grower.grow(&recipe).unwrap();
            let leaves: u32 = tree.sprays.iter().map(|s| s.leaf_count).sum::<u32>() + tree.leaves.len() as u32;
            let area = leaves as f32 * tree.foliage.length * tree.foliage.length * tree.foliage.half_width.max(0.1) * 2.0;
            let h = tree.foliage.height;
            rows.push((area / (h * h), name.clone(), h, leaves, tree.sprays.len(), tree.leaves.len(), tree.foliage.length));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        for r in rows.iter().take(40) {
            println!("{:<30} height {:>5.1}  leaves {:>6} ({} sprays, {} single)  leaf {:.2} m  leaf area / height^2 {:.3}", r.1, r.2, r.3, r.4, r.5, r.6, r.0);
        }
    }
}
