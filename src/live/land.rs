//! Where which tree stands. Every place of the land always grows the same tree: its kind, its seed and its size follow
//! from where it is. Kinds that share a country and a landscape share a wood (forests.txt, from TreeGen's catalogue).
//! The land itself is nothing but a formula.

use super::treegen::{species_of, Recipe};
use anyhow::{Context, Result};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

/// Width of a square of land that is planted in one go (m).
pub const CELL: f32 = 32.0;
/// From tree to tree where a wood is dense (m), for trees of middling height.
const SPACING: f32 = 7.2;
/// A wood of one kind is about so wide (m).
const WOOD: f32 = 420.0;

#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub foot: Vec3,
    pub species: u16,
    pub seed: u32,
    /// As a share of the usual height of its kind.
    pub growth: f32,
    /// How high it may get (m).
    pub height: f32,
}

pub struct Wood {
    pub name: String,
    pub trees: Vec<u16>,
    pub shrubs: Vec<u16>,
}

pub struct Land {
    /// Trees, then bushes.
    pub species: Vec<String>,
    pub tree_kinds: usize,
    pub heights: Vec<f32>,
    /// For trees from close by (live_mesh.glsl): 1 flowers in two quarters of the picture, 2 needles.
    pub flags: Vec<u32>,
    pub woods: Vec<Wood>,
}

pub fn mix(mut h: u32) -> u32 {
    h = h.wrapping_mul(747796405).wrapping_add(2891336453);
    h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277803737);
    (h >> 22) ^ h
}
fn at(x: i32, z: i32, what: u32) -> u32 {
    mix(x as u32 ^ mix(z as u32 ^ mix(what)))
}
fn share(h: u32) -> f32 {
    (h >> 8) as f32 / 16777216.0
}

/// Smooth noise from 0 to 1.
fn noise(p: Vec2, what: u32) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let f = f * f * (3.0 - 2.0 * f);
    let c = |x: i32, z: i32| share(at(i.x as i32 + x, i.y as i32 + z, what));
    let (a, b) = (c(0, 0) + (c(1, 0) - c(0, 0)) * f.x, c(0, 1) + (c(1, 1) - c(0, 1)) * f.x);
    a + (b - a) * f.y
}

/// Height of the land (m): long hills with a little unrest on them, bent like the earth.
pub fn height(x: f32, z: f32) -> f32 {
    let p = Vec2::new(x, z);
    let hills = |wide: f32, what: u32| noise(p / wide, what) * 0.7 + noise(p / (wide * 0.46) + 7.3, what + 1) * 0.3 - 0.5;
    let far = (p.length() / 9000.0).min(1.0);
    hills(2600.0, 51) * (190.0 + 520.0 * far * far) + hills(700.0, 53) * 64.0 + hills(170.0, 55) * 9.0 + hills(38.0, 57) * 0.9 - p.length_squared() / (2.0 * 6_371_000.0)
}

impl Land {
    pub fn new() -> Result<Self> {
        let mut species = species_of("tree");
        let tree_kinds = species.len();
        species.extend(species_of("shrub"));
        let heights = species.iter().map(|s| Ok(Recipe::new(s)?.number(c"height")? as f32)).collect::<Result<Vec<_>>>()?;
        // (what the skeletons say of their leaves)
        let mut grower = super::treegen::Grower::new()?;
        let flags = species
            .iter()
            .map(|s| {
                let f = grower.grow(&Recipe::new(s)?)?.foliage.flags;
                let flowers = f & (super::treegen::FOLIAGE_BLOOM | super::treegen::FOLIAGE_OUTER_BLOOM | super::treegen::FOLIAGE_OWN_ORGANS | super::treegen::FOLIAGE_ORGANS) != 0;
                Ok(flowers as u32 | ((f & super::treegen::FOLIAGE_NEEDLES != 0) as u32) << 1)
            })
            .collect::<Result<Vec<_>>>()?;
        let number: HashMap<&str, u16> = species.iter().enumerate().map(|(i, s)| (s.as_str(), i as u16)).collect();
        let mut woods = Vec::new();
        for line in include_str!("forests.txt").lines() {
            let mut parts = line.split('\t');
            let name = parts.next().unwrap_or_default().to_string();
            let find = |p: &str| number.get(p).copied().with_context(|| format!("TreeGen has no tree named {p}"));
            let trees = parts.by_ref().take_while(|&p| p != "|").map(find).collect::<Result<Vec<_>>>()?;
            woods.push(Wood { name, trees, shrubs: parts.map(find).collect::<Result<Vec<_>>>()? });
        }
        Ok(Self { species, tree_kinds, heights, flags, woods })
    }

    /// The wood that grows here, with ragged edges to its neighbours.
    pub fn wood_at(&self, p: Vec2) -> usize {
        let q = p / WOOD + (Vec2::new(noise(p / 95.0, 11), noise(p / 95.0, 12)) - 0.5) * 0.42;
        let home = q.floor();
        let mut best = (f32::MAX, 0);
        for dz in -1..=1 {
            for dx in -1..=1 {
                let (x, z) = (home.x as i32 + dx, home.y as i32 + dz);
                let middle = Vec2::new(x as f32 + 0.15 + 0.7 * share(at(x, z, 21)), z as f32 + 0.15 + 0.7 * share(at(x, z, 22)));
                let d = middle.distance_squared(q);
                if d < best.0 {
                    best = (d, at(x, z, 23) as usize % self.woods.len());
                }
            }
        }
        best.1
    }

    /// How densely trees stand here, from 0 in a clearing to 1.
    fn density(p: Vec2) -> f32 {
        let wide = noise(p / 330.0, 31) * 0.65 + noise(p / 90.0, 32) * 0.35;
        ((wide - 0.27) / 0.16).clamp(0.0, 1.0) * (0.72 + 0.28 * noise(p / 40.0, 33))
    }

    /// The trees and bushes of a square of land.
    pub fn plant(&self, cell: (i32, i32)) -> Vec<Place> {
        let mut places = Vec::new();
        self.scatter(cell, SPACING, 0, &mut |p, h, wood| {
            if share(mix(h + 2)) >= Self::density(p) {
                return None;
            }
            // A few kinds of a wood are common, the others scattered.
            let pick = share(mix(h + 3)).powf(1.5) * wood.trees.len() as f32;
            let species = wood.trees[(pick as usize).min(wood.trees.len() - 1)];
            // Tall trees need more room than the grid gives.
            (share(mix(h + 4)) < (15.0 / self.heights[species as usize]).powi(2).clamp(0.22, 1.0)).then_some(species)
        }, &mut places);
        self.scatter(cell, 5.4, 70, &mut |p, h, wood| {
            // Bushes like the light at the edges of woods, and stand in groups.
            let trees = Self::density(p);
            let group = noise(p / 23.0, 71);
            if wood.shrubs.is_empty() || share(mix(h + 2)) > (0.9 - 0.62 * trees) * ((group - 0.42) * 5.0).clamp(0.03, 1.0) {
                return None;
            }
            // one kind to a group, mostly
            let which = noise(p / 31.0, 72) * 0.8 + share(mix(h + 3)) * 0.2;
            Some(wood.shrubs[(which * wood.shrubs.len() as f32) as usize % wood.shrubs.len()])
        }, &mut places);
        places
    }

    /// One place in every square of a grid, shifted by chance: never on top of each other, never in rows. `choose` gets
    /// the place, its random number and its wood, and says what stands there.
    fn scatter(&self, cell: (i32, i32), spacing: f32, what: u32, choose: &mut dyn FnMut(Vec2, u32, &Wood) -> Option<u16>, places: &mut Vec<Place>) {
        let n = (CELL / spacing).round() as i32;
        let step = CELL / n as f32;
        for k in 0..n * n {
            let (x, z) = (cell.0 * n + k % n, cell.1 * n + k / n);
            let h = at(x, z, what);
            let p = Vec2::new(x as f32 + 0.06 + 0.88 * share(h), z as f32 + 0.06 + 0.88 * share(mix(h))) * step;
            let Some(species) = choose(p, h, &self.woods[self.wood_at(p)]) else { continue };
            let growth = 0.72 + 0.44 * share(mix(h + 5));
            let y = height(p.x, p.y) - 0.06;
            places.push(Place { foot: Vec3::new(p.x, y, p.y), species, seed: mix(h + 6), growth, height: self.heights[species as usize] * growth });
        }
    }
}
