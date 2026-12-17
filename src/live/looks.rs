//! What the renderer's material rules (tri.rchit, textures.rs) ask of a kind of plant, worked out for TreeGen's: how
//! bright its leaves are, how much light goes through them, and whether trees of it vary in hue.

use super::bench::on_all_cores;
use super::treegen::{Grower, Recipe, FOLIAGE_BLOOM, FOLIAGE_NEEDLES, FOLIAGE_ORGANS, FOLIAGE_OUTER_BLOOM, FOLIAGE_OWN_ORGANS};
use anyhow::Result;

#[derive(Clone, Copy, Debug)]
pub struct Look {
    /// The factor that brings its leaves to the brightness of all foliage (textures.rs FOLIAGE_LUMINANCE), with the tint
    /// that the renderer's own trees have from their materials.
    pub gain: [f32; 3],
    /// Light that goes through a leaf, relative to its colour (the renderer's species tint x its gain x the mean of a
    /// translucency map).
    pub trans: [f32; 3],
    /// Green trees vary from one to the next (shared.glsl treeTint). Blossom and autumn leaves keep their colour.
    pub is_tinted: bool,
    /// For trees from close by (live_mesh.glsl): 1 flowers in two quarters of the picture, 2 needles.
    pub flags: u32,
}

impl Look {
    /// Leaves as TreeGen paints them, for measuring.
    pub const PLAIN: Self = Self { gain: [1.0; 3], trans: [1.0; 3], is_tinted: false, flags: 0 };
}

/// Mean luminance of foliage, as the renderer has it for every species.
const FOLIAGE_LUMINANCE: f32 = 0.09;
/// 2 x TRANS_GAIN x the mean of a translucency map (renderer.rs).
const THROUGH: f32 = 2.0 * 8.0 * 0.33;
/// The translucency tint of the species its light was tuned on, Black Alder (assets/species; half its own trees have
/// this one), and that of its pines.
const BROADLEAF: [f32; 3] = [0.21, 0.27, 0.12];
const CONIFER: [f32; 3] = [0.24, 0.27, 0.16];
/// What Unreal's leaf tint does to its trees' colour (tri.rchit ueTint of the middle of assets/species: a little less
/// red and green, so a cooler, deeper green).
const LEAF_TINT: [f32; 3] = [0.84, 0.88, 1.0];

fn luminance(c: [f32; 3]) -> f32 {
    c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722
}

/// `pictures`: the mean colour (linear) of the leaves in every kind's picture.
pub fn looks(species: &[String], pictures: &[[f32; 3]]) -> Result<Vec<Look>> {
    // The leaves of a tree multiply their picture: by how much, on average.
    let means = on_all_cores(
        species.len(),
        || Grower::new().expect("no memory for a skeleton"),
        |grower, i| -> Result<([f32; 3], u32)> {
            let tree = grower.grow(&Recipe::new(&species[i])?)?;
            let (mut sum, mut count) = ([0f32; 3], 0f32);
            for s in tree.sprays {
                let n = s.leaf_count as f32;
                (0..3).for_each(|c| sum[c] += s.colour[c] * 0.945 * n);
                count += n;
            }
            for l in tree.leaves {
                (0..3).for_each(|c| sum[c] += l.colour[c]);
                count += 1.0;
            }
            let mean = [0, 1, 2].map(|c| pictures[i][c] * sum[c] / count.max(1.0));
            Ok((mean, tree.foliage.flags))
        },
    )
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let is_green = |c: [f32; 3]| c[1] >= c[0] * 0.95 && c[1] >= c[2];
    let mut gains: Vec<f32> = means.iter().filter(|m| is_green(m.0)).map(|m| FOLIAGE_LUMINANCE / luminance(m.0).max(1e-3)).collect();
    gains.sort_by(f32::total_cmp);
    let usual = gains[gains.len() / 2];
    println!("Foliage: {} of {} kinds are green; leaves x{usual:.2} to the renderer's brightness", gains.len(), species.len());
    Ok(means
        .into_iter()
        .map(|(mean, flags)| {
            let bright = luminance(mean).max(1e-3);
            let green = is_green(mean);
            // Blossom and autumn leaves are as much brighter than green ones as TreeGen paints them.
            let gain = if green { (FOLIAGE_LUMINANCE / bright).clamp(0.12, 1.6) } else { usual.min(0.32 / bright) };
            // (blossom and autumn leaves keep their hue)
            let tinted = if green { LEAF_TINT } else { [luminance(LEAF_TINT); 3] };
            let gain3 = tinted.map(|t| t * gain / luminance(LEAF_TINT));
            let tint = if flags & FOLIAGE_NEEDLES != 0 { CONIFER } else { BROADLEAF };
            // (no leaf lets more light through than a good third of it)
            let most = (0.36 / (bright * gain * THROUGH * luminance(tint))).min(1.0);
            let flowers = flags & (FOLIAGE_BLOOM | FOLIAGE_OUTER_BLOOM | FOLIAGE_OWN_ORGANS | FOLIAGE_ORGANS) != 0;
            Look { gain: gain3, trans: tint.map(|t| t * THROUGH * most), is_tinted: green, flags: flowers as u32 | ((flags & FOLIAGE_NEEDLES != 0) as u32) << 1 }
        })
        .collect())
}
