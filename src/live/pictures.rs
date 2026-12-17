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
}

const FORMATS: [vk::Format; 4] = [vk::Format::BC7_SRGB_BLOCK, vk::Format::BC5_UNORM_BLOCK, vk::Format::BC7_SRGB_BLOCK, vk::Format::BC5_UNORM_BLOCK];

impl Pictures {
    pub fn new(gpu: &Gpu, species: &[String], size: u32) -> Result<Self> {
        let mips = size.ilog2() - 1; // blocks are four texels wide
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let make = |i: usize| super::bake::create_array(gpu, size, mips, species.len() as u32, FORMATS[i], usage, "live pictures");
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
        for (b, names) in species.chunks(BATCH).enumerate() {
            let painted = on_all_cores(names.len(), || (), |_, i| blocks(&names[i], size, mips)).into_iter().collect::<Result<Vec<_>>>()?;
            let mut copies: [Vec<vk::BufferImageCopy>; 4] = Default::default();
            let mut at = 0;
            for (i, (pictures, mask)) in painted.into_iter().enumerate() {
                cuts.push(mask);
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
        Ok(Self { images, masks: Masks::new(gpu, &cuts)?, size })
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        for image in &mut self.images {
            gpu.destroy_image(image);
        }
        self.masks.destroy(gpu);
    }
}

/// All four pictures of a kind of tree, compressed, with their smaller copies, and the masks of its leaves.
fn blocks(species: &str, size: u32, mips: u32) -> Result<([Vec<Vec<u8>>; 4], Vec<u8>)> {
    const RESOLUTION: &CStr = c"resolution";
    let mut recipe = Recipe::new(species)?;
    recipe.set(RESOLUTION, size as f64)?;
    let [bark, leaf] = paint(&recipe)?;
    // Hollows of the bark hold less light than rays of this length find.
    let mut colour = bark.colour;
    for (texel, orm) in colour.levels[0].chunks_mut(4).zip(bark.orm.levels[0].chunks(4)) {
        for c in &mut texel[..3] {
            *c = (*c as f32 * (orm[0] as f32 / 255.0).sqrt()) as u8;
        }
    }
    colour.levels.truncate(1);
    let mask = cut(&leaf.colour.levels[0], size as usize);
    Ok(([shrink(colour, mips, false), shrink(bark.normal, mips, true), shrink(leaf.colour, mips, false), shrink(leaf.normal, mips, true)], mask))
}

/// Compresses a picture and all its smaller copies. TreeGen's own ones keep thin needles.
fn shrink(picture: Picture, mips: u32, is_normal: bool) -> Vec<Vec<u8>> {
    let mut level = Vec::new();
    (0..mips)
        .map(|mip| {
            let side = picture.size >> mip;
            level = match picture.levels.get(mip as usize) {
                Some(own) => own.clone(),
                None => super::bake::halve(&level, side as usize * 2),
            };
            if is_normal {
                crate::bc7::encode_channels(side, side, &level, &[0, 1])
            } else {
                crate::bc7::encode_image(side, side, &level)
            }
        })
        .collect()
}
