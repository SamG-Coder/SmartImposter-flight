//! The forest that grows ahead of the camera. The land is cut into squares. Close by, every plant of a square stands on
//! its own, whole: leaves and limbs are worked out anew where a ray meets them. Further out all plants of a square are
//! one grove with fewer and larger leaves, built in one go, as finely as the distance needs. Every frame the forest
//! looks what is needed, has all cores grow what is missing, and lets the graphics card build it. What is behind makes
//! room for what comes. A square never shows two things at once: the new one takes over once it stands.

use super::close::MeshRecord;
use super::far::{tint, Far, Specimen};
use super::geometry::{Builder, Job, Part};
use super::land::{Land, Place, CELL};
use super::looks::{looks, Look};
use super::merge::{Detail, Dress, Merge, TreeRecord};
use super::pictures::Pictures;
use super::pool::{fill, Arena, Pool, Span, Spans};
use super::treegen::{Grower, Kept, Plant, Recipe};
use crate::accel::{create_accel_in, make_instance};
use crate::gpu::{Buffer, Gpu};
use anyhow::Result;
use ash::vk;
use glam::{Vec2, Vec3, Vec3Swizzles};
use gpu_allocator::MemoryLocation;
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Places for records on the graphics card. Instances name them with 24 bits.
const RECORDS: usize = 1 << 17;
const MESHES: usize = 1 << 12;
/// Trees from close by that all cores may grow in a second besides the rest: each takes some 25 ms.
const CLOSE_RATE: f32 = 90.0;
/// At most so many stand as TreeGen grows them for close-ups: each has a quarter of a million triangles.
const CLOSE_MOST: usize = 32;
/// Plants and groves that are grown or wait for it at the same time: what all cores finish in a few frames.
const GROWING: usize = 160;
/// Per frame at most so many blocks are built, with so many triangles, so that no frame takes long.
const BUILDS: usize = 256;
const TRIANGLES: u32 = 1_600_000;
/// Whatever is smaller than its distance by this factor is not worth a real plant (some ten pixels).
const SMALLEST: f32 = 130.0;
const MB: u64 = 1 << 20;

type Cell = (i32, i32);

#[derive(Clone)]
pub struct Settings {
    /// Real plants stand up to here (m).
    pub reach: f32,
    /// Squares closer than this hold whole plants (m).
    pub near: f32,
    /// Leaves are thinned out as soon as one covers less than so many pixels.
    pub leaf_pixels: f32,
    pub picture_size: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { reach: 2000.0, near: 200.0, leaf_pixels: 1.5, picture_size: 512 }
    }
}

/// How a square is shown: TreeGen's own close-up plants, whole plants (with leaves that fold from close by), or a grove
/// for a ring of distance.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum Form {
    Close,
    Whole { folded: bool },
    Grove(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Owner {
    Plant(Cell, u16),
    Grove(Cell),
}

impl Owner {
    fn cell(&self) -> Cell {
        match *self {
            Owner::Plant(cell, _) | Owner::Grove(cell) => cell,
        }
    }
}

struct Task {
    owner: Owner,
    form: Form,
    places: Vec<Place>,
    /// Where the block begins: the foot of a whole plant, the corner of a grove.
    origin: Vec3,
    detail: Detail,
}

/// What the workers bring back. No block if there was no memory for it.
struct Grown {
    owner: Owner,
    form: Form,
    origin: Vec3,
    block: Option<Block>,
}

/// What rays read of a block: a skeleton, or the triangles of a plant from close by (and how many).
#[derive(Clone, Copy)]
enum Record {
    Tree(TreeRecord),
    Mesh(MeshRecord, u32),
}

struct Block {
    stay: Span,
    pass: Option<Span>,
    record: Record,
    /// What building it takes, once asked: sizes of the finished structures and of their scratch memory.
    sizes: Option<[(u64, u64); 2]>,
}

struct Growers {
    keeper: Arc<Mutex<Keeper>>,
    queue: Arc<(Mutex<(Vec<Task>, bool)>, Condvar)>,
    done: Receiver<Grown>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

/// Plants that have been grown, oldest first: the camera has left them behind, mostly.
#[derive(Default)]
struct Keeper {
    plants: HashMap<u64, Arc<Kept>>,
    order: std::collections::VecDeque<u64>,
    bytes: usize,
}

/// So much of the processor's memory holds grown plants.
const KEEP: usize = 6 << 30;

impl Keeper {
    fn key(place: &Place) -> u64 {
        (place.seed as u64) << 32 | (place.species as u64) << 16 | (place.height * 100.0) as u64 & 0xFFFF
    }
    fn get(&self, place: &Place) -> Option<Arc<Kept>> {
        self.plants.get(&Self::key(place)).cloned()
    }
    fn put(&mut self, place: &Place, kept: Arc<Kept>) {
        let key = Self::key(place);
        self.bytes += kept.bytes();
        if self.plants.insert(key, kept).is_none() {
            self.order.push_back(key);
        }
        while self.bytes > KEEP {
            let Some(old) = self.order.pop_front() else { break };
            if let Some(k) = self.plants.remove(&old) {
                self.bytes -= k.bytes();
            }
        }
    }
}

/// Plants lie in memory of the graphics card that the processor can write. Workers write there directly.
#[derive(Clone)]
struct Memory {
    spans: Arc<Mutex<Spans>>,
    bytes: *mut u8,
    address: u64,
}
unsafe impl Send for Memory {}

impl Growers {
    fn new(land: &Arc<Land>, looks: &Arc<Vec<Look>>, memory: &Memory) -> Self {
        let queue = Arc::new((Mutex::new((Vec::<Task>::new(), false)), Condvar::new()));
        let (send, done) = std::sync::mpsc::channel();
        let keeper = Arc::new(Mutex::new(Keeper::default()));
        // Two threads of the processor are left for the picture.
        let count = std::thread::available_parallelism().map_or(8, |n| n.get()).saturating_sub(2).max(1);
        let threads = (0..count)
            .map(|_| {
                let (queue, send, land, looks, memory, keeper) = (queue.clone(), send.clone(), land.clone(), looks.clone(), memory.clone(), keeper.clone());
                std::thread::spawn(move || grow_all(&queue, &send, &land, &looks, &memory, &keeper))
            })
            .collect();
        Self { keeper, queue, done, threads }
    }
}

/// Workers give way to the thread that makes the picture.
pub fn give_way() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        const BELOW_NORMAL: i32 = -1;
        unsafe { SetThreadPriority(GetCurrentThread(), BELOW_NORMAL) };
    }
}

fn grow_all(queue: &(Mutex<(Vec<Task>, bool)>, Condvar), send: &Sender<Grown>, land: &Land, looks: &[Look], memory: &Memory, keeper: &Mutex<Keeper>) {
    let dress = |place: &Place| {
        let look = looks[place.species as usize];
        Dress { pictures: place.species as u32, look, seed: tint(place.seed, &look) }
    };
    give_way();
    let memory = memory.clone();
    let mut grower = Grower::new().expect("no memory for a skeleton");
    let mut recipes: HashMap<u16, Recipe> = HashMap::new();
    let mut merge = Merge::default();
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
        if task.form == Form::Close {
            let place = task.places[0];
            let recipe = recipes.entry(place.species).or_insert_with(|| Recipe::new(&land.species[place.species as usize]).expect("a known kind"));
            let mut close = recipe.copy().expect("a copy of a recipe");
            let plant = (close.set(c"seed", (place.seed & 0xF_FFFF) as f64))
                .and_then(|_| close.set(c"height", place.height as f64))
                .and_then(|_| close.set_text(c"detail", c"closeup"))
                .and_then(|_| close.set(c"resolution", 0.0))
                .and_then(|_| Plant::grow(&close))
                .expect("every kind grows");
            let parts = plant.parts();
            let (bytes, triangles) = super::close::size(&parts);
            let stay = memory.spans.lock().unwrap().take(bytes as u64);
            let block = stay.map(|stay| {
                let to = unsafe { std::slice::from_raw_parts_mut(memory.bytes.add(stay.offset as usize), bytes) };
                let record = super::close::write(&parts, dress(&place), to).at(memory.address + stay.offset);
                Block { stay, pass: None, record: Record::Mesh(record, triangles), sizes: None }
            });
            if send.send(Grown { owner: task.owner, form: task.form, origin: task.origin, block }).is_err() {
                return;
            }
            continue;
        }
        merge.clear(task.detail);
        for place in &task.places {
            let kept = keeper.lock().unwrap().get(place);
            let kept = kept.unwrap_or_else(|| {
                let recipe = recipes.entry(place.species).or_insert_with(|| Recipe::new(&land.species[place.species as usize]).expect("a known kind"));
                let grown = (recipe.set(c"seed", (place.seed & 0xF_FFFF) as f64))
                    .and_then(|_| recipe.set(c"height", place.height as f64))
                    .and_then(|_| grower.grow(recipe))
                    .expect("every kind grows");
                let kept = Arc::new(Kept::new(&grown));
                keeper.lock().unwrap().put(place, kept.clone());
                kept
            });
            let grown = kept.grown();
            merge.add(&grown, grown.bark, place.foot - task.origin, dress(place), task.detail);
        }
        let (stay_size, pass_size) = merge.sizes();
        let spans = {
            let mut spans = memory.spans.lock().unwrap();
            let stay = spans.take(stay_size as u64);
            let pass = if pass_size > 0 { spans.take(pass_size as u64) } else { None };
            match (stay, pass) {
                (Some(stay), pass) if pass.is_some() || pass_size == 0 => Some((stay, pass)),
                (stay, pass) => {
                    for span in [stay, pass].into_iter().flatten() {
                        spans.give(span);
                    }
                    None
                }
            }
        };
        let block = spans.map(|(stay, pass)| {
            let slice = |span: Span, size: usize| unsafe { std::slice::from_raw_parts_mut(memory.bytes.add(span.offset as usize), size) };
            let mut none = [0u8; 0];
            let record = merge.write(slice(stay, stay_size), pass.map(|p| slice(p, pass_size)).unwrap_or(&mut none));
            let record = record.at(memory.address + stay.offset, memory.address + pass.map_or(0, |p| p.offset));
            Block { stay, pass, record: Record::Tree(record), sizes: None }
        });
        if send.send(Grown { owner: task.owner, form: task.form, origin: task.origin, block }).is_err() {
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

/// A block as it stands on the graphics card.
struct Standing {
    form: Form,
    /// TreeGen's own triangles: its record is in the list of meshes.
    mesh: bool,
    origin: Vec3,
    record: u32,
    stay: Span,
    shapes: [Option<Shape>; 2],
    triangles: u32,
    round_pieces: u32,
}

struct Square {
    places: Vec<Place>,
    /// What it should be shown as now.
    wanted: Option<Form>,
    plants: Vec<Option<Standing>>,
    plants_coming: Vec<Option<Form>>,
    grove: Option<Standing>,
    grove_coming: Option<Form>,
    /// Its plants have been counted as seen.
    seen: bool,
}

impl Square {
    fn stop_waiting(&mut self, owner: Owner) {
        match owner {
            Owner::Grove(_) => self.grove_coming = None,
            Owner::Plant(_, i) => self.plants_coming[i as usize] = None,
        }
    }
}

/// Built in the last frame. Now its true size is known, and it moves to where it stays.
struct Building {
    owner: Owner,
    standing: Standing,
    pass: Option<Span>,
    rough: [Option<vk::AccelerationStructureKHR>; 2],
}

#[derive(Default, Clone, Copy)]
pub struct Counts {
    /// Plants grown since the start: each time a block is grown, all of its plants.
    pub grown: u64,
    /// Plants new to the picture since the start: not counting those that were there with other detail.
    pub new: u64,
    pub standing: usize,
    pub waiting: usize,
    pub triangles: u64,
    pub round_pieces: u64,
    pub skeleton_bytes: u64,
    pub shape_bytes: u64,
    /// Frames in which plants had to wait for memory.
    pub short_of_memory: u64,
    /// Milliseconds of the main thread, summed: deciding, then taking in.
    pub prepare_ms: f64,
    pub update_ms: f64,
    /// of taking in: what was built, what was grown, what rays meet
    pub parts_ms: [f64; 3],
}

pub struct Forest {
    pub land: Arc<Land>,
    pub settings: Settings,
    pub pictures: Pictures,
    pub records: Buffer,
    free: Vec<u32>,
    /// of trees from close by
    pub mesh_records: Buffer,
    free_meshes: Vec<u32>,
    /// The camera before, and how fast it goes (m/s).
    last_eye: Option<(Vec3, Instant)>,
    speed: f32,
    builder: Builder,
    memory: Buffer,
    spans: Arc<Mutex<Spans>>,
    shapes: Pool,
    rough: [Arena; 2],
    scratch: Arena,
    corners: Arena,
    queries: vk::QueryPool,
    growers: Growers,
    squares: HashMap<Cell, Square>,
    growing: usize,
    ready: Vec<Grown>,
    building: Vec<Building>,
    /// For this frame's commands.
    jobs: Vec<Job>,
    copies: Vec<(vk::AccelerationStructureKHR, vk::AccelerationStructureKHR)>,
    /// No longer needed once the frame that is being drawn is done.
    leaving: Vec<Standing>,
    spent: Vec<vk::AccelerationStructureKHR>,
    passed: Vec<Span>,
    frame: usize,
    pub instances: Vec<vk::AccelerationStructureInstanceKHR>,
    pub counts: Counts,
    kinds: Vec<bool>,
    /// Trees beyond the reach of real ones, to the horizon, and what their impostors are baked from (once).
    pub far: Far,
    pub specimens: Vec<Specimen>,
    /// Squares whose real plants stand now.
    real: std::collections::HashSet<Cell>,
}

impl Forest {
    pub fn new(gpu: &Gpu, settings: Settings) -> Result<Self> {
        anyhow::ensure!(gpu.round_limbs, "living trees need a card that meets round limbs in hardware (VK_NV_ray_tracing_linear_swept_spheres)");
        let land = Arc::new(Land::new()?);
        let start = Instant::now();
        let pictures = Pictures::new(gpu, &land.species, settings.picture_size)?;
        println!(
            "Living forest: {} woods of {} kinds of trees and {} of bushes. Bark and leaves painted in {:.1} s, {} texels wide",
            land.woods.len(),
            land.tree_kinds,
            land.species.len() - land.tree_kinds,
            start.elapsed().as_secs_f32(),
            pictures.size
        );
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let input = storage | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let shape = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        const MEMORY: u64 = 2600 * MB;
        let mut memory = gpu.create_buffer(MEMORY, input, MemoryLocation::CpuToGpu, "live plants")?;
        let spans = Arc::new(Mutex::new(Spans::new(MEMORY)));
        let access = Memory { spans: spans.clone(), bytes: memory.mapped().as_mut_ptr(), address: memory.addr };
        let mut builder = Builder::new(gpu, pictures.masks.map)?;
        builder.flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
        let queries = unsafe {
            let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(2 * BUILDS as u32);
            gpu.device.create_query_pool(&info, None)?
        };
        let looks = Arc::new(looks(&land.species, &pictures.means)?);
        let specimens = super::far::specimens(&land, &looks)?;
        let far = Far::new(gpu, &land, &specimens, &looks)?;
        Ok(Self {
            far,
            real: Default::default(),
            specimens,
            growers: Growers::new(&land, &looks, &access),
            kinds: vec![false; land.species.len()],
            land,
            settings,
            pictures,
            records: gpu.create_buffer((RECORDS * std::mem::size_of::<TreeRecord>()) as u64, storage, MemoryLocation::CpuToGpu, "live records")?,
            free: (0..RECORDS as u32).rev().collect(),
            mesh_records: gpu.create_buffer((MESHES * std::mem::size_of::<MeshRecord>()) as u64, storage, MemoryLocation::CpuToGpu, "live mesh records")?,
            free_meshes: (0..MESHES as u32).rev().collect(),
            last_eye: None,
            speed: 0.0,
            builder,
            memory,
            spans,
            shapes: Pool::new(gpu, 3700 * MB, shape, MemoryLocation::GpuOnly, "live shapes")?,
            rough: [Arena::new(gpu, 224 * MB, shape, "live rough shapes")?, Arena::new(gpu, 224 * MB, shape, "live rough shapes")?],
            scratch: Arena::new(gpu, 224 * MB, storage, "live build scratch")?,
            corners: Arena::new(gpu, 128 * MB, input, "live leaf corners")?,
            queries,
            squares: HashMap::new(),
            growing: 0,
            ready: Vec::new(),
            building: Vec::new(),
            jobs: Vec::new(),
            copies: Vec::new(),
            leaving: Vec::new(),
            spent: Vec::new(),
            passed: Vec::new(),
            frame: 0,
            instances: Vec::new(),
            counts: Counts::default(),
        })
    }

    /// The form a square should take at this distance; `now`: the one it has, kept a little longer at the edges.
    fn form(&self, distance: f32, now: Option<Form>) -> Form {
        let near = self.settings.near;
        let folded = match now {
            Some(Form::Whole { folded: true }) => distance < 66.0,
            _ => distance < 60.0,
        };
        let whole_now = matches!(now, Some(Form::Whole { .. } | Form::Close));
        if distance < near * if whole_now { 1.08 } else { 1.0 } {
            return Form::Whole { folded };
        }
        // (at the edge of two rings the one it has stays)
        if let Some(Form::Grove(k)) = now {
            let (low, high) = (near * 2f32.powi(k as i32), near * 2f32.powi(k as i32 + 1));
            if distance > low * 0.92 && distance < high * 1.08 {
                return Form::Grove(k);
            }
        }
        Form::Grove((distance / near).log2().floor().max(0.0) as u32)
    }

    /// How finely a form is handed over. `pixel`: how wide one is at a metre.
    fn detail(&self, form: Form, pixel: f32) -> Detail {
        let near = self.settings.near;
        match form {
            Form::Close => Detail::FULL,
            Form::Whole { folded } => Detail { pixel: 0.0, leaf_pixels: self.settings.leaf_pixels, columns: if folded { 3 } else { 2 }, whole: true },
            // (for the middle of the ring)
            Form::Grove(k) => Detail { pixel: pixel * near * 2f32.powi(k as i32) * 1.41, leaf_pixels: self.settings.leaf_pixels, columns: 2, whole: false },
        }
    }

    /// While the last frame is still being drawn: which plants are needed, and which are not any more.
    pub fn prepare(&mut self, eye: Vec3, forward: Vec3, pixel: f32) {
        let start = Instant::now();
        self.prepare_inner(eye, forward, pixel);
        self.counts.prepare_ms += start.elapsed().as_secs_f64() * 1000.0;
    }

    fn prepare_inner(&mut self, eye: Vec3, forward: Vec3, pixel: f32) {
        let now = Instant::now();
        if let Some((before, then)) = self.last_eye {
            let dt = (now - then).as_secs_f32();
            if dt > 1e-4 {
                self.speed += ((eye - before).length() / dt - self.speed) * (dt * 2.0).min(1.0);
            }
        }
        self.last_eye = Some((eye, now));
        self.far.prepare(eye, forward);
        let reach = self.settings.reach;
        if reach <= 0.0 {
            return; // (--live-reach 0: every tree its impostor, to compare them with the real ones)
        }
        let look = forward.xz().normalize_or(Vec2::NEG_Y);
        // Squares to both sides of the picture stay a while. Close ones stand all around: they cast shadows.
        let in_sight = |middle: Vec2, slack: f32| {
            let to = middle - eye.xz();
            let d = to.length();
            d < 120.0 + slack || (d < reach + CELL + slack && to.dot(look) > (0.55 - slack * 0.002) * d - CELL)
        };
        let middle = |c: Cell| Vec2::new(c.0 as f32 + 0.5, c.1 as f32 + 0.5) * CELL;
        let gone: Vec<_> = self.squares.keys().copied().filter(|&c| !in_sight(middle(c), 80.0)).collect();
        for cell in gone {
            let square = self.squares.remove(&cell).unwrap();
            self.leaving.extend(square.plants.into_iter().flatten().chain(square.grove));
        }
        let home = (eye.xz() / CELL).floor();
        let n = (reach / CELL).ceil() as i32 + 1;
        for z in -n..=n {
            for x in -n..=n {
                let cell = (home.x as i32 + x, home.y as i32 + z);
                if !self.squares.contains_key(&cell) && in_sight(middle(cell), 0.0) {
                    let places = self.land.plant(cell);
                    let count = places.len();
                    let square = Square { places, wanted: None, plants: (0..count).map(|_| None).collect(), plants_coming: vec![None; count], grove: None, grove_coming: None, seen: false };
                    self.squares.insert(cell, square);
                }
            }
        }

        // The plants that TreeGen grows for close-ups: as close as all cores can grow them at this speed, and not too many.
        let close = (CLOSE_RATE / (2.0 * 0.012 * self.speed.max(1.0))).clamp(14.0, 70.0);
        let mut closest: Vec<(f32, Cell, u16)> = Vec::new();
        for (&cell, square) in &self.squares {
            if (middle(cell) - eye.xz()).length() > close + CELL {
                continue;
            }
            for (i, place) in square.places.iter().enumerate() {
                let d = (place.foot + Vec3::Y * place.height * 0.5).distance(eye);
                let is_close = square.plants[i].as_ref().is_some_and(|p| p.form == Form::Close);
                if d < close * if is_close { 1.15 } else { 1.0 } {
                    // (those that are close already keep their place a little longer)
                    closest.push((if is_close { d * 0.85 } else { d }, cell, i as u16));
                }
            }
        }
        closest.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        closest.truncate(CLOSE_MOST);
        let is_close = |cell: Cell, i: u16| closest.iter().any(|c| c.1 == cell && c.2 == i);
        // What is missing, the most urgent first. (Only those that are handed out become tasks.)
        let mut wanted: Vec<(f32, Owner, Form)> = Vec::new();
        let mut waiting = 0;
        let mut forms = Vec::new();
        for (&cell, square) in &self.squares {
            if square.places.is_empty() {
                continue;
            }
            let ground = square.places[0].foot.y;
            let distance = ((Vec3::new(middle(cell).x, ground, middle(cell).y) - eye).length() - CELL * 0.7).max(0.0);
            let form = self.form(distance, square.wanted);
            forms.push((cell, form));
            let shown_at_all = square.grove.is_some() || square.plants.iter().any(|p| p.is_some());
            // (what has nothing yet comes first; finer detail for what is there already waits a little)
            let later = if shown_at_all { 150.0 } else { 0.0 };
            match form {
                Form::Grove(_) => {
                    let tall = square.places.iter().map(|p| p.height).fold(0.0, f32::max);
                    if distance > tall * SMALLEST || square.grove_coming.is_some() || square.grove.as_ref().is_some_and(|g| g.form == form) {
                        continue;
                    }
                    waiting += 1;
                    wanted.push((distance + later, Owner::Grove(cell), form));
                }
                Form::Whole { .. } | Form::Close => {
                    for (i, place) in square.places.iter().enumerate() {
                        let form = if is_close(cell, i as u16) { Form::Close } else { form };
                        if square.plants_coming[i].is_some() || square.plants[i].as_ref().is_some_and(|p| p.form == form) {
                            continue;
                        }
                        waiting += 1;
                        let d = (place.foot + Vec3::Y * place.height * 0.5).distance(eye);
                        wanted.push((d + later, Owner::Plant(cell, i as u16), form));
                    }
                }
            }
        }
        for (cell, form) in forms {
            self.squares.get_mut(&cell).unwrap().wanted = Some(form);
        }
        self.counts.waiting = waiting;
        let room = GROWING.saturating_sub(self.growing);
        if wanted.len() > room && room > 0 {
            wanted.select_nth_unstable_by(room - 1, |a, b| a.0.total_cmp(&b.0));
        }
        wanted.truncate(room);
        wanted.sort_unstable_by(|a, b| b.0.total_cmp(&a.0)); // workers take from the end
        if !wanted.is_empty() {
            let mut queue = self.growers.queue.0.lock().unwrap();
            let before = std::mem::take(&mut queue.0);
            for (_, owner, form) in wanted {
                let detail = self.detail(form, pixel);
                let square = self.squares.get_mut(&owner.cell()).unwrap();
                let task = match owner {
                    Owner::Grove(cell) => {
                        square.grove_coming = Some(form);
                        let origin = Vec3::new(cell.0 as f32 * CELL, square.places[0].foot.y, cell.1 as f32 * CELL);
                        Task { owner, form, places: square.places.clone(), origin, detail }
                    }
                    Owner::Plant(_, i) => {
                        square.plants_coming[i as usize] = Some(form);
                        let place = square.places[i as usize];
                        Task { owner, form, places: vec![place], origin: place.foot, detail }
                    }
                };
                queue.0.push(task);
                self.growing += 1;
            }
            queue.0.extend(before);
            drop(queue);
            self.growers.queue.1.notify_all();
        }
    }

    fn remove(&mut self, gpu: &Gpu, standing: Standing) {
        if standing.mesh {
            self.free_meshes.push(standing.record);
        } else {
            self.free.push(standing.record);
        }
        self.spans.lock().unwrap().give(standing.stay);
        for shape in standing.shapes.into_iter().flatten() {
            unsafe { gpu.accel_fn.destroy_acceleration_structure(shape.raw, None) };
            self.shapes.spans.give(shape.span);
        }
    }

    /// Once the last frame has been drawn: moves what it built to where it stays, and takes in what has been grown.
    pub fn update(&mut self, gpu: &Gpu) -> Result<()> {
        let start = Instant::now();
        let done = self.update_inner(gpu);
        self.counts.update_ms += start.elapsed().as_secs_f64() * 1000.0;
        done
    }

    fn update_inner(&mut self, gpu: &Gpu) -> Result<()> {
        let t0 = Instant::now();
        self.copies.clear();
        self.jobs.clear();
        for raw in self.spent.drain(..) {
            unsafe { gpu.accel_fn.destroy_acceleration_structure(raw, None) };
        }
        for standing in std::mem::take(&mut self.leaving) {
            self.remove(gpu, standing);
        }
        {
            let mut spans = self.spans.lock().unwrap();
            for span in self.passed.drain(..) {
                spans.give(span);
            }
        }

        // --- What the last frame built
        let building = std::mem::take(&mut self.building);
        let mut sizes = vec![0u64; building.len() * 2];
        if !building.is_empty() {
            unsafe { gpu.device.get_query_pool_results(self.queries, 0, &mut sizes, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
        }
        for (i, mut b) in building.into_iter().enumerate() {
            self.spent.extend(b.rough.iter().flatten());
            self.passed.extend(b.pass);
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
            if b.pass.is_some() {
                // rays only read what stays
                let at = b.standing.record as usize * std::mem::size_of::<TreeRecord>();
                let record: TreeRecord = *bytemuck::from_bytes(&self.records.mapped()[at..at + std::mem::size_of::<TreeRecord>()]);
                fill(&mut self.records, at, bytemuck::bytes_of(&record.without_pass()));
            }
            let cell = b.owner.cell();
            if !fits {
                self.counts.short_of_memory += 1;
            }
            let Some(square) = self.squares.get_mut(&cell).filter(|_| fits) else {
                if let Some(square) = self.squares.get_mut(&cell) {
                    square.stop_waiting(b.owner);
                }
                self.copies.retain(|c| !b.standing.shapes.iter().flatten().any(|s| s.raw == c.1));
                self.remove(gpu, b.standing);
                continue;
            };
            square.stop_waiting(b.owner);
            let old = match b.owner {
                Owner::Grove(_) => square.grove.replace(b.standing),
                Owner::Plant(_, i) => square.plants[i as usize].replace(b.standing),
            };
            if !square.seen {
                square.seen = true;
                self.counts.new += square.places.len() as u64;
                for p in &square.places {
                    self.kinds[p.species as usize] = true;
                }
            }
            self.leaving.extend(old);
        }
        // Squares that have what they want let go of what they had.
        for square in self.squares.values_mut() {
            let all_plants = square.plants.iter().all(|p| p.is_some());
            match square.wanted {
                Some(Form::Whole { .. } | Form::Close) if all_plants => self.leaving.extend(square.grove.take()),
                Some(Form::Grove(k)) if square.grove.as_ref().is_some_and(|g| g.form == Form::Grove(k)) => self.leaving.extend(square.plants.iter_mut().filter_map(|p| p.take())),
                _ => {}
            }
        }
        self.frame += 1;

        let t1 = Instant::now();
        // --- What has been grown
        while let Ok(grown) = self.growers.done.try_recv() {
            self.growing -= 1;
            self.ready.push(grown);
        }
        let side = self.frame & 1;
        self.rough[side].clear();
        self.scratch.clear();
        self.corners.clear();
        let mut triangles = 0;
        let mut rest = Vec::new();
        for mut grown in std::mem::take(&mut self.ready) {
            let cell = grown.owner.cell();
            if self.building.len() >= BUILDS || triangles >= TRIANGLES {
                rest.push(grown);
                continue;
            }
            let Some(mut block) = grown.block.take() else {
                self.counts.short_of_memory += 1;
                if let Some(square) = self.squares.get_mut(&cell) {
                    square.stop_waiting(grown.owner);
                }
                continue;
            };
            if !self.squares.contains_key(&cell) {
                // the camera has moved on
                let mut spans = self.spans.lock().unwrap();
                spans.give(block.stay);
                if let Some(pass) = block.pass {
                    spans.give(pass);
                }
                continue;
            }
            if let Record::Mesh(mesh, total) = block.record {
                let sizes = *block.sizes.get_or_insert_with(|| [self.builder.mesh_sizes(gpu, &mesh, total), (0, 0)]);
                let fits = (triangles == 0 || triangles + total <= TRIANGLES)
                    && sizes[0].0 + 512 <= self.rough[side].left()
                    && sizes[0].1 + 512 <= self.scratch.left()
                    && !self.free_meshes.is_empty();
                if !fits {
                    rest.push(Grown { block: Some(block), ..grown });
                    continue;
                }
                self.counts.grown += 1;
                triangles += total;
                let record = self.free_meshes.pop().unwrap();
                fill(&mut self.mesh_records, record as usize * std::mem::size_of::<MeshRecord>(), bytemuck::bytes_of(&mesh));
                let place = self.rough[side].take(sizes[0].0).unwrap() - self.rough[side].buffer.addr;
                let (into, _) = create_accel_in(gpu, self.rough[side].buffer.raw, place, sizes[0].0, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)?;
                let scratch = self.scratch.take(sizes[0].1).unwrap();
                self.jobs.push(Job { mesh: Some((mesh, total)), number: record, tree: TreeRecord::default(), part: Part::Leaves, corners: 0, scratch, into });
                let standing = Standing { form: grown.form, mesh: true, origin: grown.origin, record, stay: block.stay, shapes: [None, None], triangles: total, round_pieces: 0 };
                self.building.push(Building { owner: grown.owner, standing, pass: None, rough: [None, Some(into)] });
                continue;
            }
            let Record::Tree(tree) = block.record else { unreachable!() };
            let parts = [Part::Limbs, Part::Leaves];
            let more = Part::Leaves.count(&tree);
            let sizes = *block.sizes.get_or_insert_with(|| parts.map(|p| if p.count(&tree) > 0 { self.builder.sizes(gpu, &tree, p) } else { (0, 0) }));
            let fits = self.building.len() < BUILDS
                && (triangles == 0 || triangles + more <= TRIANGLES)
                && sizes.iter().map(|s| s.0 + 512).sum::<u64>() <= self.rough[side].left()
                && sizes.iter().map(|s| s.1 + 512).sum::<u64>() <= self.scratch.left()
                && Part::Leaves.bytes(&tree) + 512 <= self.corners.left()
                && !self.free.is_empty();
            if tree.cards() > super::geometry::MOST_LEAVES {
                // (cannot happen with the land as it is: a square would need a hundred whole oaks)
                self.spans.lock().unwrap().give(block.stay);
                continue;
            }
            if !fits {
                rest.push(Grown { block: Some(block), ..grown });
                continue;
            }
            self.counts.grown += tree.kind_count as u64;
            triangles += more;
            let record = self.free.pop().unwrap();
            let at = record as usize * std::mem::size_of::<TreeRecord>();
            fill(&mut self.records, at, bytemuck::bytes_of(&tree));
            let mut rough = [None; 2];
            for (k, part) in parts.into_iter().enumerate() {
                if part.count(&tree) == 0 {
                    continue;
                }
                let place = self.rough[side].take(sizes[k].0).unwrap() - self.rough[side].buffer.addr;
                let (into, _) = create_accel_in(gpu, self.rough[side].buffer.raw, place, sizes[k].0, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)?;
                rough[k] = Some(into);
                let corners = if part == Part::Leaves { self.corners.take(part.bytes(&tree)).unwrap() } else { 0 };
                self.jobs.push(Job { mesh: None, number: record, tree, part, corners, scratch: self.scratch.take(sizes[k].1).unwrap(), into });
            }
            let standing = Standing { form: grown.form, mesh: false, origin: grown.origin, record, stay: block.stay, shapes: [None, None], triangles: more, round_pieces: tree.piece_count };
            self.building.push(Building { owner: grown.owner, standing, pass: block.pass, rough });
        }
        self.ready = rest;

        let t2 = Instant::now();
        // --- What rays can meet now
        self.instances.clear();
        self.counts.standing = 0;
        self.counts.triangles = 0;
        self.counts.round_pieces = 0;
        let flags = vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE;
        self.far.update(gpu)?;
        let mut real = std::collections::HashSet::with_capacity(self.real.len() + 64);
        for (&cell, square) in &self.squares {
            let all_plants = square.plants.iter().all(|p| p.is_some());
            let show_grove = square.grove.is_some() && !(matches!(square.wanted, Some(Form::Whole { .. } | Form::Close)) && all_plants);
            let (grove, plants) = if show_grove { (square.grove.as_ref(), None) } else { (None, Some(square.plants.iter().flatten())) };
            if grove.is_some() || square.plants.iter().any(|p| p.is_some()) {
                self.counts.standing += square.places.len();
                real.insert(cell);
            }
            for now in grove.into_iter().chain(plants.into_iter().flatten()) {
                self.counts.triangles += now.triangles as u64;
                self.counts.round_pieces += now.round_pieces as u64;
                let m = glam::Affine3A::from_translation(now.origin);
                let hits = if now.mesh { [super::HIT_MESH; 2] } else { [super::HIT_LIMB, super::HIT_LEAF] };
                for (shape, hit) in now.shapes.iter().zip(hits) {
                    if let Some(shape) = shape {
                        self.instances.push(make_instance(&m, now.record, 1, hit, flags, shape.address));
                    }
                }
            }
        }
        // the far trees of squares whose real plants came or went
        for &cell in real.difference(&self.real) {
            self.far.show_real(cell, true);
        }
        for &cell in self.real.difference(&real) {
            self.far.show_real(cell, false);
        }
        // (a far cell that came this frame has not heard of its squares yet)
        for cell in std::mem::take(&mut self.far.fresh) {
            if real.contains(&cell) {
                self.far.show_real(cell, true);
            }
        }
        self.real = real;
        self.far.gather();
        self.instances.extend_from_slice(&self.far.instances);
        self.counts.skeleton_bytes = self.spans.lock().unwrap().used;
        self.counts.shape_bytes = self.shapes.spans.used;
        self.counts.parts_ms[0] += (t1 - t0).as_secs_f64() * 1000.0;
        self.counts.parts_ms[1] += (t2 - t1).as_secs_f64() * 1000.0;
        self.counts.parts_ms[2] += t2.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Before rays are traced: builds new blocks, and moves the last ones together.
    pub fn record(&mut self, gpu: &Gpu, cb: vk::CommandBuffer) {
        let d = &gpu.device;
        self.far.record(gpu, cb);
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
                // (a block without leaves has only one: its query is answered by the other)
                let shape = b.rough[k].or(b.rough[1 - k]).expect("a block has something");
                unsafe {
                    gpu.accel_fn.cmd_write_acceleration_structures_properties(cb, &[shape], vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, self.queries, (2 * i + k) as u32)
                };
            }
        }
    }

    /// Of the kinds of plants, how many have been seen.
    pub fn kinds_seen(&self) -> usize {
        self.kinds.iter().filter(|&&k| k).count()
    }

    /// Builds one specimen as the near trees are built, so that the renderer's baker can trace it. Returns its instances.
    pub fn place_specimen(&mut self, gpu: &Gpu, specimen: &Specimen, bytes: &mut Buffer) -> Result<Vec<vk::AccelerationStructureInstanceKHR>> {
        fill(bytes, 0, &specimen.bytes);
        let tree = specimen.record.at(bytes.addr, 0);
        let record = *self.free.last().expect("a free record");
        fill(&mut self.records, record as usize * std::mem::size_of::<TreeRecord>(), bytemuck::bytes_of(&tree));
        for raw in self.spent.drain(..) {
            unsafe { gpu.accel_fn.destroy_acceleration_structure(raw, None) };
        }
        self.rough[0].clear();
        self.scratch.clear();
        self.corners.clear();
        self.jobs.clear();
        let mut instances = Vec::new();
        for (part, hit) in [(Part::Limbs, super::HIT_LIMB), (Part::Leaves, super::HIT_LEAF)] {
            if part.count(&tree) == 0 {
                continue;
            }
            let (size, work) = self.builder.sizes(gpu, &tree, part);
            let room = "a single tree fits";
            let place = self.rough[0].take(size).expect(room) - self.rough[0].buffer.addr;
            let (into, address) = create_accel_in(gpu, self.rough[0].buffer.raw, place, size, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)?;
            let corners = if part == Part::Leaves { self.corners.take(part.bytes(&tree)).expect(room) } else { 0 };
            self.jobs.push(Job { mesh: None, number: record, tree, part, corners, scratch: self.scratch.take(work).expect(room), into });
            self.spent.push(into);
            let flags = vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE;
            instances.push(make_instance(&glam::Affine3A::IDENTITY, record, 0xFF, hit, flags, address));
        }
        Ok(instances)
    }

    pub fn record_specimen(&mut self, gpu: &Gpu, cb: vk::CommandBuffer) {
        self.builder.record_cards(gpu, cb, self.records.addr, &self.jobs);
        self.builder.record_builds(gpu, cb, &self.jobs);
        let build = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        let (read, write) = (vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR, vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR);
        gpu.memory_barrier(cb, build, write, build, read);
        self.jobs.clear();
    }

    /// Nothing is missing within reach.
    pub fn is_complete(&self) -> bool {
        self.far.is_complete() && self.growing == 0 && self.ready.is_empty() && self.building.is_empty() && self.counts.waiting == 0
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
        for b in [&mut self.records, &mut self.mesh_records, &mut self.memory, &mut self.shapes.buffer, &mut self.scratch.buffer, &mut self.corners.buffer] {
            gpu.destroy_buffer(b);
        }
        for r in &mut self.rough {
            gpu.destroy_buffer(&mut r.buffer);
        }
    }
}
