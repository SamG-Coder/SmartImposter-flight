//! TreeGen (vendor/treegen) as the flight needs it: skeletons of trees, and pictures of their bark and leaves.

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};
use std::ffi::{c_char, CStr, CString};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Point {
    pub at: [f32; 3],
    pub radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Limb {
    pub first_point: u32,
    pub point_count: u32,
    pub level: u32,
    pub young: f32,
    pub phase: f32,
    pub loops: f32,
    pub open: [f32; 2],
    pub length: f32,
    pub tile_height: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Bark {
    pub young: [f32; 3],
    pub transition: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Spray {
    pub first_point: u32,
    pub point_count: u32,
    pub leaf_count: u32,
    pub first_leaf: u32,
    pub random: u32,
    pub start: f32,
    pub phase: f32,
    pub length: f32,
    pub cluster: [f32; 3],
    pub open_foot: f32,
    pub colour: [f32; 3],
    pub open_end: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Leaf {
    pub base: [f32; 3],
    pub length: f32,
    pub direction: [f32; 3],
    pub half_width: f32,
    pub side: [f32; 3],
    pub tile: u32,
    pub normal: [f32; 3],
    pub pad0: f32,
    pub colour: [f32; 3],
    pub pad1: f32,
}

pub const FOLIAGE_NEEDLES: u32 = 8;
pub const FOLIAGE_ORGANS: u32 = 64;
pub const FOLIAGE_BLOOM: u32 = 128;
pub const FOLIAGE_OUTER_BLOOM: u32 = 256;
pub const FOLIAGE_OWN_ORGANS: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Foliage {
    pub flags: u32,
    pub group: u32,
    pub draws: u32,
    pub tiles: u32,
    pub forward: f32,
    pub droop: f32,
    pub length: f32,
    pub half_width: f32,
    pub length_spread: f32,
    pub variation: f32,
    pub fold: f32,
    pub cup: f32,
    pub curl: f32,
    pub twist: f32,
    pub hang: f32,
    pub bloom: f32,
    pub leaf: [f32; 3],
    pub reach: f32,
    pub tip: [f32; 3],
    pub height: f32,
    pub organ_random: u32,
    pub organ_density: f32,
    pub organ_size: f32,
    pub youth: f32,
    pub box_min: [f32; 3],
    pub pad0: f32,
    pub box_max: [f32; 3],
    pub pad1: f32,
}

#[repr(C)]
struct SkeletonData {
    size: u32,
    point_count: u32,
    limb_count: u32,
    spray_count: u32,
    leaf_count: u32,
    points: *const Point,
    limbs: *const Limb,
    sprays: *const Spray,
    leaves: *const Leaf,
    foliage: Foliage,
    bark: Bark,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawImage {
    texels: *const u8,
    width: u32,
    height: u32,
    levels: u32,
}

#[repr(C)]
struct RawPart {
    size: u32,
    is_leaf: u32,
    vertex_count: u32,
    index_count: u32,
    positions: *const f32,
    normals: *const f32,
    colours: *const f32,
    uvs: *const f32,
    indices: *const u32,
    colour: RawImage,
    normal: RawImage,
    orm: RawImage,
    solid_from: u32,
}

macro_rules! opaque { ($($name:ident),*) => { $(#[repr(C)] struct $name { _private: [u8; 0] })* } }
opaque!(RawRecipe, RawSkeleton, RawPlant);

extern "C" {
    fn tg_last_error() -> *const c_char;
    fn tg_set_threads_per_plant(count: u32);
    fn tg_species_count() -> u32;
    fn tg_species_name(number: u32) -> *const c_char;
    fn tg_species_kind(number: u32) -> *const c_char;
    fn tg_recipe_create(species: *const c_char, out: *mut *mut RawRecipe) -> i32;
    fn tg_recipe_destroy(recipe: *mut RawRecipe);
    fn tg_recipe_copy(recipe: *const RawRecipe, out: *mut *mut RawRecipe) -> i32;
    fn tg_recipe_set_number(recipe: *mut RawRecipe, setting: *const c_char, value: f64) -> i32;
    fn tg_recipe_set_text(recipe: *mut RawRecipe, setting: *const c_char, value: *const c_char) -> i32;
    fn tg_recipe_get_number(recipe: *const RawRecipe, setting: *const c_char, value: *mut f64) -> i32;
    fn tg_skeleton_create(out: *mut *mut RawSkeleton) -> i32;
    fn tg_skeleton_destroy(skeleton: *mut RawSkeleton);
    fn tg_skeleton_grow(skeleton: *mut RawSkeleton, recipe: *const RawRecipe, data: *mut SkeletonData) -> i32;
    fn tg_grow(recipe: *const RawRecipe, out: *mut *mut RawPlant) -> i32;
    fn tg_paint_tree(recipe: *const RawRecipe, out: *mut *mut RawPlant) -> i32;
    fn tg_plant_part(plant: *const RawPlant, number: u32, part: *mut RawPart) -> i32;
    fn tg_plant_destroy(plant: *mut RawPlant);
    fn tg_plant_part_count(plant: *const RawPlant) -> u32;
}

fn check(code: i32) -> Result<()> {
    if code != 0 {
        bail!("TreeGen: {}", unsafe { CStr::from_ptr(tg_last_error()) }.to_string_lossy());
    }
    Ok(())
}

/// Every plant of a kind that TreeGen knows, by name.
pub fn species_of(kind: &str) -> Vec<String> {
    let text = |p: *const c_char| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { tg_set_threads_per_plant(1) };
    (0..unsafe { tg_species_count() })
        .filter(|&i| text(unsafe { tg_species_kind(i) }) == kind)
        .map(|i| text(unsafe { tg_species_name(i) }))
        .collect()
}

/// Every tree that TreeGen knows, by name.
pub fn tree_species() -> Vec<String> {
    species_of("tree")
}

/// What one tree is grown from.
pub struct Recipe(*mut RawRecipe);
unsafe impl Send for Recipe {}
unsafe impl Sync for Recipe {}

impl Recipe {
    pub fn new(species: &str) -> Result<Self> {
        let name = CString::new(species)?;
        let mut raw = std::ptr::null_mut();
        check(unsafe { tg_recipe_create(name.as_ptr(), &mut raw) })?;
        Ok(Self(raw))
    }
    pub fn copy(&self) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check(unsafe { tg_recipe_copy(self.0, &mut raw) })?;
        Ok(Self(raw))
    }
    pub fn set(&mut self, setting: &CStr, value: f64) -> Result<()> {
        check(unsafe { tg_recipe_set_number(self.0, setting.as_ptr(), value) })
    }
    pub fn set_text(&mut self, setting: &CStr, value: &CStr) -> Result<()> {
        check(unsafe { tg_recipe_set_text(self.0, setting.as_ptr(), value.as_ptr()) })
    }
    pub fn number(&self, setting: &CStr) -> Result<f64> {
        let mut value = 0.0;
        check(unsafe { tg_recipe_get_number(self.0, setting.as_ptr(), &mut value) })?;
        Ok(value)
    }
}
impl Drop for Recipe {
    fn drop(&mut self) {
        unsafe { tg_recipe_destroy(self.0) }
    }
}

/// A tree without its triangles. The slices live until the next one is grown.
pub struct Grown<'a> {
    pub points: &'a [Point],
    pub limbs: &'a [Limb],
    pub sprays: &'a [Spray],
    pub leaves: &'a [Leaf],
    pub foliage: Foliage,
    pub bark: Bark,
}

/// A grown plant kept in the processor's memory, so that it need not be grown again for other detail.
pub struct Kept {
    points: Vec<Point>,
    limbs: Vec<Limb>,
    sprays: Vec<Spray>,
    leaves: Vec<Leaf>,
    foliage: Foliage,
    bark: Bark,
}

impl Kept {
    pub fn new(grown: &Grown) -> Self {
        Self { points: grown.points.to_vec(), limbs: grown.limbs.to_vec(), sprays: grown.sprays.to_vec(), leaves: grown.leaves.to_vec(), foliage: grown.foliage, bark: grown.bark }
    }
    pub fn grown(&self) -> Grown<'_> {
        Grown { points: &self.points, limbs: &self.limbs, sprays: &self.sprays, leaves: &self.leaves, foliage: self.foliage, bark: self.bark }
    }
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.points[..]) + std::mem::size_of_val(&self.limbs[..]) + std::mem::size_of_val(&self.sprays[..]) + std::mem::size_of_val(&self.leaves[..])
    }
}

/// Grows one tree after the other in the same memory.
pub struct Grower(*mut RawSkeleton);
unsafe impl Send for Grower {}

impl Grower {
    pub fn new() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check(unsafe { tg_skeleton_create(&mut raw) })?;
        Ok(Self(raw))
    }
    pub fn grow(&mut self, recipe: &Recipe) -> Result<Grown<'_>> {
        fn list<'a, T>(start: *const T, count: u32) -> &'a [T] {
            if count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(start, count as usize) } }
        }
        let mut d: SkeletonData = unsafe { std::mem::zeroed() };
        d.size = std::mem::size_of::<SkeletonData>() as u32;
        check(unsafe { tg_skeleton_grow(self.0, recipe.0, &mut d) })?;
        Ok(Grown {
            points: list(d.points, d.point_count),
            limbs: list(d.limbs, d.limb_count),
            sprays: list(d.sprays, d.spray_count),
            leaves: list(d.leaves, d.leaf_count),
            foliage: d.foliage,
            bark: d.bark,
        })
    }
}
impl Drop for Grower {
    fn drop(&mut self) {
        unsafe { tg_skeleton_destroy(self.0) }
    }
}

/// The leaves of a tree as TreeGen's own mesh has them.
pub struct LeafCards {
    pub positions: Vec<f32>,
    pub colours: Vec<f32>,
    pub uvs: Vec<f32>,
}

pub fn leaf_cards(recipe: &Recipe) -> Result<LeafCards> {
    let mut plant = std::ptr::null_mut();
    check(unsafe { tg_grow(recipe.0, &mut plant) })?;
    let mut part: RawPart = unsafe { std::mem::zeroed() };
    part.size = std::mem::size_of::<RawPart>() as u32;
    let found = check(unsafe { tg_plant_part(plant, 1, &mut part) });
    let list = |start: *const f32, each: usize| unsafe { std::slice::from_raw_parts(start, part.vertex_count as usize * each) }.to_vec();
    let cards = found.map(|_| LeafCards { positions: list(part.positions, 3), colours: list(part.colours, 3), uvs: list(part.uvs, 2) });
    unsafe { tg_plant_destroy(plant) };
    cards
}

/// A part of a plant as TreeGen made it: wood, or leaves.
pub struct Mesh<'a> {
    pub positions: &'a [[f32; 3]],
    pub normals: &'a [[f32; 3]],
    pub colours: &'a [[f32; 3]],
    pub uvs: &'a [[f32; 2]],
    pub indices: &'a [[u32; 3]],
    /// Triangles from here on are cut out already: leaves that are modelled.
    pub solid_from: u32,
    pub is_leaf: bool,
}

/// A whole plant from TreeGen, with all its triangles.
pub struct Plant(*mut RawPlant);

impl Plant {
    pub fn grow(recipe: &Recipe) -> Result<Self> {
        let mut plant = std::ptr::null_mut();
        check(unsafe { tg_grow(recipe.0, &mut plant) })?;
        Ok(Self(plant))
    }
    pub fn parts(&self) -> Vec<Mesh<'_>> {
        (0..unsafe { tg_plant_part_count(self.0) })
            .filter_map(|k| {
                let mut part: RawPart = unsafe { std::mem::zeroed() };
                part.size = std::mem::size_of::<RawPart>() as u32;
                check(unsafe { tg_plant_part(self.0, k, &mut part) }).ok()?;
                let list = |start: *const f32, each: usize| unsafe { std::slice::from_raw_parts(start, part.vertex_count as usize * each) };
                let triangles = (part.index_count / 3) as usize;
                Some(Mesh {
                    positions: bytemuck::cast_slice(list(part.positions, 3)),
                    normals: bytemuck::cast_slice(list(part.normals, 3)),
                    colours: bytemuck::cast_slice(list(part.colours, 3)),
                    uvs: bytemuck::cast_slice(list(part.uvs, 2)),
                    indices: bytemuck::cast_slice(unsafe { std::slice::from_raw_parts(part.indices, triangles * 3) }),
                    solid_from: part.solid_from / 3,
                    is_leaf: part.is_leaf != 0,
                })
            })
            .collect()
    }
}
impl Drop for Plant {
    fn drop(&mut self) {
        unsafe { tg_plant_destroy(self.0) }
    }
}
unsafe impl Send for Plant {}

/// A picture with its smaller copies, as far as TreeGen made them itself.
pub struct Picture {
    pub size: u32,
    pub levels: Vec<Vec<u8>>,
}

/// The pictures of bark or leaves: colour in sRGB, normals, and occlusion, roughness, metal and height.
pub struct Look {
    pub colour: Picture,
    pub normal: Picture,
    pub orm: Picture,
}

/// Bark and leaves of a species.
pub fn paint(recipe: &Recipe) -> Result<[Look; 2]> {
    let mut plant = std::ptr::null_mut();
    check(unsafe { tg_paint_tree(recipe.0, &mut plant) })?;
    let picture = |image: RawImage| {
        let (mut levels, mut at) = (Vec::new(), image.texels);
        for level in 0..=image.levels {
            let bytes = ((image.width >> level).max(1) as usize).pow(2) * 4;
            levels.push(unsafe { std::slice::from_raw_parts(at, bytes) }.to_vec());
            at = unsafe { at.add(bytes) };
        }
        Picture { size: image.width, levels }
    };
    let look = |number: u32| -> Result<Look> {
        let mut part: RawPart = unsafe { std::mem::zeroed() };
        part.size = std::mem::size_of::<RawPart>() as u32;
        check(unsafe { tg_plant_part(plant, number, &mut part) })?;
        Ok(Look { colour: picture(part.colour), normal: picture(part.normal), orm: picture(part.orm) })
    };
    let looks = look(0).and_then(|bark| Ok([bark, look(1)?]));
    unsafe { tg_plant_destroy(plant) };
    looks
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a tree from close by is made of, and what growing it costs (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn close_up_trees() {
        unsafe { tg_set_threads_per_plant(1) };
        let species = tree_species();
        let start = std::time::Instant::now();
        let mut totals = [0f64; 4];
        let count = 24;
        for i in 0..count {
            let name = &species[i * 29 % species.len()];
            let mut recipe = Recipe::new(name).unwrap();
            recipe.set_text(c"detail", c"closeup").unwrap();
            recipe.set(c"resolution", 0.0).unwrap();
            recipe.set(c"seed", (7 + i) as f64).unwrap();
            let t = std::time::Instant::now();
            let mut plant = std::ptr::null_mut();
            check(unsafe { tg_grow(recipe.0, &mut plant) }).unwrap();
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let parts = unsafe { tg_plant_part_count(plant) };
            let mut line = format!("{name:<28} {ms:>6.1} ms");
            for k in 0..parts {
                let mut part: RawPart = unsafe { std::mem::zeroed() };
                part.size = std::mem::size_of::<RawPart>() as u32;
                check(unsafe { tg_plant_part(plant, k, &mut part) }).unwrap();
                line += &format!(" | part {k} {} {:>7} corners {:>7} triangles", if part.is_leaf != 0 { "leaf" } else { "wood" }, part.vertex_count, part.index_count / 3);
                totals[k.min(1) as usize * 2] += part.vertex_count as f64;
                totals[k.min(1) as usize * 2 + 1] += part.index_count as f64 / 3.0;
            }
            println!("{line}");
            unsafe { tg_plant_destroy(plant) };
        }
        println!("on one thread: {:.1} ms a tree; wood {:.0} corners {:.0} triangles, leaves {:.0} corners {:.0} triangles", start.elapsed().as_secs_f64() * 1000.0 / count as f64, totals[0] / count as f64, totals[1] / count as f64, totals[2] / count as f64, totals[3] / count as f64);
    }
}
