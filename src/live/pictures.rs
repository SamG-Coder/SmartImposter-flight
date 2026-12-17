//! Bark and leaves of every kind of tree, painted by TreeGen when the program starts: colours and normals, each kind a
//! layer of one image. Nothing of it is read from disk.

use super::bench::on_all_cores;
use super::masks::{cut, Masks};
use super::treegen::{paint, Picture, Recipe};
use crate::gpu::{Gpu, Image};
use anyhow::Result;
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::ffi::CStr;

/// Colour of bark, its normals, colour of leaves, their normals: the order of `livePictures` in live_hit.glsl.
pub struct Pictures {
    pub images: [Image; 4],
    pub masks: Masks,
    pub size: u32,
    /// The mean colour (linear) of the leaves of every kind.
    pub means: Vec<[f32; 3]>,
}

const FORMATS: [vk::Format; 4] = [vk::Format::BC7_SRGB_BLOCK, vk::Format::BC5_UNORM_BLOCK, vk::Format::BC7_SRGB_BLOCK, vk::Format::BC5_UNORM_BLOCK];

impl Pictures {
    pub fn new(gpu: &Gpu, species: &[String], size: u32) -> Result<Self> {
        let mips = size.ilog2() - 1; // blocks are four texels wide
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let make = |i: usize| create_array(gpu, size, mips, species.len() as u32, FORMATS[i], usage, "live pictures");
        let images = [make(0)?, make(1)?, make(2)?, make(3)?];
        let turn = |old, new, from, to| {
            gpu.one_time(|cb| {
                for image in &images {
                    let range = vk::ImageSubresourceRange { level_count: mips, layer_count: species.len() as u32, ..crate::gpu::color_range(0, 1) };
                    let b = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(from)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(to)
                        .old_layout(old)
                        .new_layout(new)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image.raw)
                        .subresource_range(range)];
                    unsafe { gpu.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
                }
            })
        };
        turn(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags2::NONE, vk::AccessFlags2::TRANSFER_WRITE)?;
        let each: u64 = (0..mips).map(|m| (size as u64 >> m).pow(2)).sum();
        const BATCH: usize = 32;
        let mut staging = gpu.create_buffer(each * 4 * BATCH as u64, vk::BufferUsageFlags::TRANSFER_SRC, MemoryLocation::CpuToGpu, "live pictures staging")?;
        let mut cuts = Vec::new();
        let mut means = Vec::new();
        for (b, names) in species.chunks(BATCH).enumerate() {
            let painted = on_all_cores(names.len(), || (), |_, i| blocks(&names[i], size, mips)).into_iter().collect::<Result<Vec<_>>>()?;
            let mut copies: [Vec<vk::BufferImageCopy>; 4] = Default::default();
            let mut at = 0;
            for (i, (pictures, mask, mean)) in painted.into_iter().enumerate() {
                cuts.push(mask);
                means.push(mean);
                for (copies, levels) in copies.iter_mut().zip(&pictures) {
                    for (mip, bytes) in levels.iter().enumerate() {
                        staging.mapped()[at..at + bytes.len()].copy_from_slice(bytes);
                        let side = size >> mip;
                        copies.push(vk::BufferImageCopy {
                            buffer_offset: at as u64,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: mip as u32,
                                base_array_layer: (b * BATCH + i) as u32,
                                layer_count: 1,
                            },
                            image_extent: vk::Extent3D { width: side, height: side, depth: 1 },
                            ..Default::default()
                        });
                        at += bytes.len();
                    }
                }
            }
            gpu.one_time(|cb| {
                for (image, copies) in images.iter().zip(&copies) {
                    unsafe { gpu.device.cmd_copy_buffer_to_image(cb, staging.raw, image.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, copies) };
                }
            })?;
        }
        gpu.destroy_buffer(&mut staging);
        turn(vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::AccessFlags2::TRANSFER_WRITE, vk::AccessFlags2::SHADER_READ)?;
        Ok(Self { images, masks: Masks::new(gpu, &cuts)?, size, means })
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        for image in &mut self.images {
            gpu.destroy_image(image);
        }
        self.masks.destroy(gpu);
    }
}

/// The four pictures of a kind, compressed, with their smaller copies; the masks of its leaves; and their mean colour.
type Blocks = ([Vec<Vec<u8>>; 4], Vec<u8>, [f32; 3]);

fn blocks(species: &str, size: u32, mips: u32) -> Result<Blocks> {
    const RESOLUTION: &CStr = c"resolution";
    let mut recipe = Recipe::new(species)?;
    recipe.set(RESOLUTION, size as f64)?;
    let [bark, leaf] = paint(&recipe)?;
    // Bark covers all of its picture: alpha holds how open its hollows lie (pl.ao in live_limb.rchit).
    let mut colour = bark.colour;
    for (texel, orm) in colour.levels[0].chunks_mut(4).zip(bark.orm.levels[0].chunks(4)) {
        texel[3] = orm[0];
    }
    colour.levels.truncate(1);
    let linear = |v: u8| (v as f32 / 255.0).powf(2.2);
    let (mut mean, mut count) = ([0f32; 3], 0f32);
    for t in leaf.colour.levels[0].chunks(4).filter(|t| t[3] >= 128) {
        (0..3).for_each(|c| mean[c] += linear(t[c]));
        count += 1.0;
    }
    let mean = mean.map(|v| v / count.max(1.0));
    let mask = cut(&leaf.colour.levels[0], size as usize);
    // Leaves have nothing around them: what is there takes the colour and the normal of the nearest leaf, so that smaller
    // copies and filtering never mix them with it (bleed).
    let (mut leaf_colour, mut leaf_normal) = (leaf.colour, leaf.normal);
    let mut level = Vec::new();
    for mip in 0..mips as usize {
        let side = (size >> mip) as usize;
        level = match leaf_colour.levels.get(mip) {
            Some(own) => own.clone(),
            None => {
                let finer = std::mem::take(&mut level);
                let mut smaller = halve(&finer, side * 2);
                keep_coverage(&finer, &mut smaller);
                smaller
            }
        };
        let alpha: Vec<u8> = level.chunks(4).map(|t| t[3]).collect();
        fill_around(&mut level, &alpha, side);
        if mip < leaf_colour.levels.len() {
            leaf_colour.levels[mip] = level.clone();
        } else {
            leaf_colour.levels.push(level.clone());
        }
        if leaf_normal.levels.len() <= mip {
            let finer = leaf_normal.levels[mip - 1].clone();
            leaf_normal.levels.push(halve(&finer, side * 2));
        }
        fill_around(&mut leaf_normal.levels[mip], &alpha, side);
    }
    Ok(([shrink(colour, mips, false), shrink(bark.normal, mips, true), shrink(leaf_colour, mips, false), shrink(leaf_normal, mips, true)], mask, mean))
}

/// Gives texels where `alpha` says there is no leaf the colour of the leaves around them, from near to far (pull-push:
/// averages of what is there over ever larger squares, then back down). Alpha itself is left as it is.
pub fn fill_around(texels: &mut [u8], alpha: &[u8], side: usize) {
    // what is known at each size: sums of colour times weight, and of weight
    let mut levels: Vec<(usize, Vec<[f32; 4]>)> = Vec::new();
    let first: Vec<[f32; 4]> = (0..side * side)
        .map(|i| {
            let w = if alpha[i] >= 128 { 1.0 } else { 0.0 };
            [texels[i * 4] as f32 * w, texels[i * 4 + 1] as f32 * w, texels[i * 4 + 2] as f32 * w, w]
        })
        .collect();
    levels.push((side, first));
    while levels.last().unwrap().0 > 1 {
        let (n, finer) = levels.last().unwrap();
        let half = n / 2;
        let coarse: Vec<[f32; 4]> = (0..half * half)
            .map(|i| {
                let (x, y) = (i % half * 2, i / half * 2);
                let mut sum = [0.0; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let t = finer[(y + dy) * n + x + dx];
                    for c in 0..4 {
                        sum[c] += t[c];
                    }
                }
                sum
            })
            .collect();
        levels.push((half, coarse));
    }
    // back down: a texel that knows nothing takes what the square around it knows
    for k in (0..levels.len() - 1).rev() {
        let (n, coarse) = (levels[k + 1].0, levels[k + 1].1.clone());
        let (fine_n, fine) = &mut levels[k];
        for y in 0..*fine_n {
            for x in 0..*fine_n {
                let t = &mut fine[y * *fine_n + x];
                if t[3] <= 0.0 {
                    let c = coarse[(y / 2).min(n - 1) * n + (x / 2).min(n - 1)];
                    if c[3] > 0.0 {
                        *t = [c[0] / c[3], c[1] / c[3], c[2] / c[3], 1.0].map(|v| v * 1e-3);
                    }
                }
            }
        }
    }
    let known = &levels[0].1;
    for i in 0..side * side {
        if alpha[i] < 128 && known[i][3] > 0.0 {
            for c in 0..3 {
                texels[i * 4 + c] = (known[i][c] / known[i][3]).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Leaves are cut out where alpha is below `EDGE`. Averaging alpha for a smaller copy makes them thinner, until they are
/// gone from afar: alpha is scaled so that as much of the smaller copy is leaf as of the larger one.
fn keep_coverage(finer: &[u8], smaller: &mut [u8]) {
    const EDGE: f32 = 0.45 * 255.0;
    let share = |texels: &[u8], scale: f32| texels.chunks(4).filter(|t| t[3] as f32 * scale >= EDGE).count() as f32 / (texels.len() / 4) as f32;
    let wanted = share(finer, 1.0);
    let (mut low, mut high) = (0.25f32, 4.0f32);
    for _ in 0..20 {
        let middle = (low * high).sqrt();
        if share(smaller, middle) < wanted {
            low = middle;
        } else {
            high = middle;
        }
    }
    let scale = (low * high).sqrt();
    for t in smaller.chunks_mut(4) {
        t[3] = (t[3] as f32 * scale).round().min(255.0) as u8;
    }
}

/// Compresses a picture and all its smaller copies. TreeGen's own ones keep thin needles.
fn shrink(picture: Picture, mips: u32, is_normal: bool) -> Vec<Vec<u8>> {
    let mut level = Vec::new();
    (0..mips)
        .map(|mip| {
            let side = picture.size >> mip;
            level = match picture.levels.get(mip as usize) {
                Some(own) => own.clone(),
                None => halve(&level, side as usize * 2),
            };
            if is_normal {
                crate::bc7::encode_channels(side, side, &level, &[0, 1])
            } else {
                crate::bc7::encode_image(side, side, &level)
            }
        })
        .collect()
}

/// An image with layers, which `Gpu::create_image` has not.
fn create_array(gpu: &Gpu, side: u32, mips: u32, layers: u32, format: vk::Format, usage: vk::ImageUsageFlags, name: &str) -> Result<Image> {
    let d = &gpu.device;
    unsafe {
        let raw = d.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: side, height: side, depth: 1 })
                .mip_levels(mips)
                .array_layers(layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let alloc = gpu.allocator.lock().unwrap().allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
            name,
            requirements: d.get_image_memory_requirements(raw),
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
        })?;
        d.bind_image_memory(raw, alloc.memory(), alloc.offset())?;
        let is_depth = usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        let range = vk::ImageSubresourceRange {
            aspect_mask: if is_depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR },
            base_mip_level: 0,
            level_count: mips,
            base_array_layer: 0,
            layer_count: layers,
        };
        let kind = if is_depth { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY };
        let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(raw).view_type(kind).format(format).subresource_range(range), None)?;
        Ok(Image { raw, alloc: Some(alloc), view, mip_views: Vec::new(), format, width: side, height: side })
    }
}

/// Half as wide, by averaging. `n` is the width before.
fn halve(texels: &[u8], n: usize) -> Vec<u8> {
    let half = n / 2;
    let mut out = Vec::with_capacity(half * half * 4);
    for y in 0..half {
        for x in 0..half {
            for c in 0..4 {
                let at = |dx: usize, dy: usize| texels[((2 * y + dy) * n + 2 * x + dx) * 4 + c] as u32;
                out.push(((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How much of a leaf picture is leaf, before and after compression (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn leaves_keep_their_outline() {
        for name in ["English Oak", "Silver Birch", "Sugar Maple", "Ginkgo"] {
            let mut recipe = Recipe::new(name).unwrap();
            recipe.set(c"resolution", 512.0).unwrap();
            let [_, leaf] = paint(&recipe).unwrap();
            let side = leaf.colour.size as usize;
            let texels = &leaf.colour.levels[0];
            let raw = texels.chunks(4).filter(|t| t[3] >= 115).count() as f64 / (side * side) as f64;
            let blocks = crate::bc7::encode_image(side as u32, side as u32, texels);
            let mut kept = 0usize;
            for (b, block) in blocks.chunks(16).enumerate() {
                let decoded = crate::bc7::decode_block(block.try_into().unwrap());
                kept += decoded.iter().filter(|t| t[3] >= 115).count();
                let _ = b;
            }
            let mut filled = texels.clone();
            let alpha: Vec<u8> = texels.chunks(4).map(|t| t[3]).collect();
            fill_around(&mut filled, &alpha, side);
            let edge = (0..side * side)
                .filter(|&i| alpha[i] < 128 && [1isize, -1, side as isize, -(side as isize)].iter().any(|d| alpha.get((i as isize + d) as usize).is_some_and(|&a| a >= 128)))
                .map(|i| {
                    let near = [1isize, -1, side as isize, -(side as isize)].iter().map(|d| (i as isize + d) as usize).find(|&j| alpha.get(j).is_some_and(|&a| a >= 128)).unwrap();
                    (0..3).map(|c| (filled[i * 4 + c] as f64 - filled[near * 4 + c] as f64).abs()).sum::<f64>()
                })
                .collect::<Vec<_>>();
            println!("   next to a leaf, the colour where there is none differs from it by {:.1} of 765 on average", edge.iter().sum::<f64>() / edge.len().max(1) as f64);
            let colour_under = texels.chunks(4).filter(|t| t[3] < 8).map(|t| t[0] as f64 + t[1] as f64 + t[2] as f64).sum::<f64>()
                / texels.chunks(4).filter(|t| t[3] < 8).count().max(1) as f64;
            println!("{name:<14} leaf {:.1}% of the picture, {:.1}% after compression; colour where there is none: {:.0} of 765", raw * 100.0, kept as f64 / (side * side) as f64 * 100.0, colour_under);
        }
    }
}
