//! Grows bark and leaves on the graphics card and bakes a tree into a small picture, straight from its skeleton.
//! Nothing in between is ever stored: the vertex shaders work out every leaf and every piece of a limb where they
//! draw it.

use super::pictures::Pictures;
use super::merge::TreeRecord;
use super::treegen::Foliage;
use crate::gpu::{color_range, Buffer, Gpu, Image};
use anyhow::{Context, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use gpu_allocator::MemoryLocation;

/// Fine texels along a side of a texel of the finished picture.
pub const FINE: u32 = 2;
const ALBEDO: vk::Format = vk::Format::R8G8B8A8_UNORM;
const NORMAL: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DEPTH: vk::Format = vk::Format::D32_SFLOAT;

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}

/// `LiveBake` in live.glsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BakeRecord {
    pub right: [f32; 3],
    pub half_width: f32,
    pub up: [f32; 3],
    pub half_height: f32,
    pub toward: [f32; 3],
    pub radius: f32,
    pub centre: [f32; 3],
    pub tree: u32,
    pub rect: [f32; 4],
    pub leaf_step: u32,
    pub leaf_scale: f32,
    pub thinnest: f32,
    pub pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawPush {
    trees: u64,
    bakes: u64,
    bake: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResolvePush {
    from: [i32; 2],
    to: [i32; 2],
    size: [i32; 2],
    fine: i32,
}

/// The middle of a plant's box, and half its size.
fn middle(foliage: &Foliage) -> (Vec3, Vec3) {
    let (low, high) = (Vec3::from(foliage.box_min), Vec3::from(foliage.box_max));
    ((low + high) * 0.5, (high - low) * 0.5)
}

impl BakeRecord {
    /// The picture of a plant for rays that come from direction `toward`, `height` texels high.
    pub fn new(foliage: &Foliage, number: u32, toward: Vec3, height: u32) -> (Self, [u32; 2]) {
        let up = if toward.y.abs() > 0.999 { Vec3::NEG_Z } else { Vec3::Y };
        let right = up.cross(toward).normalize();
        let up = toward.cross(right);
        let (centre, h) = middle(foliage);
        let along = |axis: Vec3| h.x * axis.x.abs() + h.y * axis.y.abs() + h.z * axis.z.abs();
        // a texel of air around it, for filtering
        let half_height = along(up) * (1.0 + 2.0 / height as f32);
        let texel = 2.0 * half_height / height as f32;
        let width = ((2.0 * along(right) / texel).ceil() as u32 + 2).next_multiple_of(8).min(4 * height);
        let leaf = foliage.length * foliage.half_width.max(0.2) * 2.0 / texel;
        // leaves below a texel only cost time: fewer and larger ones cover as much
        let leaf_step = (1.4 / leaf.max(0.02)).powi(2).clamp(1.0, 64.0) as u32;
        let record = Self {
            right: right.into(),
            half_width: texel * width as f32 * 0.5,
            up: up.into(),
            half_height,
            toward: toward.into(),
            radius: h.length(),
            centre: centre.into(),
            tree: number,
            rect: [0.0; 4],
            leaf_step,
            leaf_scale: (leaf_step as f32).sqrt(),
            thinnest: texel * 0.35,
            pad: 0.0,
        };
        (record, [width, height])
    }
}

/// A tile of the finished pictures.
#[derive(Clone, Copy)]
pub struct Tile {
    pub at: [u32; 2],
    pub size: [u32; 2],
}

pub struct Baker {
    scratch: [Image; 3],
    side: u32,
    sampler: [vk::Sampler; 2],
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    resolve_layout: vk::PipelineLayout,
    limbs: vk::Pipeline,
    leaves: vk::Pipeline,
    resolve: vk::Pipeline,
}

impl Baker {
    /// `into`: colour, normal, and depth with coverage of the finished pictures.
    pub fn new(gpu: &Gpu, side: u32, pictures: &Pictures, into: [&Image; 3]) -> Result<Self> {
        let d = &gpu.device;
        let attachment = |usage| usage | vk::ImageUsageFlags::SAMPLED;
        let scratch = [
            gpu.create_image(side, side, 1, ALBEDO, attachment(vk::ImageUsageFlags::COLOR_ATTACHMENT), "live scratch albedo")?,
            gpu.create_image(side, side, 1, NORMAL, attachment(vk::ImageUsageFlags::COLOR_ATTACHMENT), "live scratch normal")?,
            create_depth(gpu, side)?,
        ];
        unsafe {
            let sampler = |repeat: bool| {
                d.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                        .address_mode_u(if repeat { vk::SamplerAddressMode::REPEAT } else { vk::SamplerAddressMode::CLAMP_TO_EDGE })
                        .address_mode_v(if repeat { vk::SamplerAddressMode::REPEAT } else { vk::SamplerAddressMode::CLAMP_TO_EDGE })
                        .max_lod(vk::LOD_CLAMP_NONE),
                    None,
                )
            };
            let sampler = [sampler(true)?, sampler(false)?];
            let binding = |n: u32, ty, stages| vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(ty).descriptor_count(1).stage_flags(stages);
            let (sampled, storage) = (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::DescriptorType::STORAGE_IMAGE);
            let (fragment, compute) = (vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::COMPUTE);
            let bindings = [
                binding(0, sampled, fragment),
                binding(1, sampled, fragment),
                binding(2, sampled, compute),
                binding(3, sampled, compute),
                binding(4, sampled, compute),
                binding(5, storage, compute),
                binding(6, storage, compute),
                binding(7, storage, compute),
            ];
            let set_layout = [d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?];
            let sizes = [vk::DescriptorPoolSize { ty: sampled, descriptor_count: 5 }, vk::DescriptorPoolSize { ty: storage, descriptor_count: 3 }];
            let pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().pool_sizes(&sizes).max_sets(1), None)?;
            let set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layout))?[0];
            let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let views = [
                (sampler[0], pictures.images[0].view, read),
                (sampler[1], pictures.images[2].view, read),
                (sampler[1], scratch[0].view, read),
                (sampler[1], scratch[1].view, read),
                (sampler[1], scratch[2].view, read),
                (vk::Sampler::null(), into[0].view, vk::ImageLayout::GENERAL),
                (vk::Sampler::null(), into[1].view, vk::ImageLayout::GENERAL),
                (vk::Sampler::null(), into[2].view, vk::ImageLayout::GENERAL),
            ];
            let infos = views.map(|(s, v, l)| [vk::DescriptorImageInfo { sampler: s, image_view: v, image_layout: l }]);
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(if i < 5 { sampled } else { storage }).image_info(info)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);

            let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::VERTEX | fragment, offset: 0, size: std::mem::size_of::<DrawPush>() as u32 }];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layout).push_constant_ranges(&push), None)?;
            let push = [vk::PushConstantRange { stage_flags: compute, offset: 0, size: std::mem::size_of::<ResolvePush>() as u32 }];
            let resolve_layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layout).push_constant_ranges(&push), None)?;
            let limbs = draw_pipeline(gpu, layout, spv!("live_limb.vert"), spv!("live_limb.frag"))?;
            let leaves = draw_pipeline(gpu, layout, spv!("live_leaf.vert"), spv!("live_leaf.frag"))?;
            let module = gpu.shader_module(spv!("live_resolve.comp"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(compute).module(module).name(c"main");
            let resolve = d
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(resolve_layout)], None)
                .map_err(|e| e.1)
                .context("the pipeline that finishes living trees")?[0];
            d.destroy_shader_module(module, None);
            Ok(Self { scratch, side, sampler, pool, set, layout, resolve_layout, limbs, leaves, resolve })
        }
    }

    /// Finds places in the scratch picture for tiles of these sizes, row by row, and writes them into the records.
    /// Returns how many fit.
    pub fn arrange(&self, bakes: &mut [BakeRecord], tiles: &[Tile]) -> usize {
        let (mut x, mut y, mut row) = (0, 0, 0);
        for (i, (bake, tile)) in bakes.iter_mut().zip(tiles).enumerate() {
            let [w, h] = tile.size.map(|v| v * FINE);
            if x + w > self.side {
                (x, y, row) = (0, y + row, 0);
            }
            if y + h > self.side {
                return i;
            }
            let side = self.side as f32;
            bake.rect = [w as f32 / side, -(h as f32) / side, (2 * x + w) as f32 / side - 1.0, (2 * y + h) as f32 / side - 1.0];
            x += w;
            row = row.max(h);
        }
        bakes.len()
    }

    /// Draws all of these trees, then finishes their pictures. `records` and `bakes` are addresses of what lies in GPU
    /// memory already, in the order of `jobs`.
    pub fn record(&self, gpu: &Gpu, cb: vk::CommandBuffer, trees: u64, bakes: u64, jobs: &[(BakeRecord, TreeRecord, Tile)]) {
        let d = &gpu.device;
        let side = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: self.side, height: self.side } };
        let (color, depth) = (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS);
        let compute = vk::PipelineStageFlags2::COMPUTE_SHADER;
        let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let move_all = |back: bool| {
            for (i, image) in self.scratch.iter().enumerate() {
                let is_depth = i == 2;
                let (stage, access, target) = if is_depth {
                    (depth, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                } else {
                    (color, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                };
                let aspect = if is_depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
                let range = vk::ImageSubresourceRange { aspect_mask: aspect, ..color_range(0, 1) };
                let b = vk::ImageMemoryBarrier2::default().image(image.raw).subresource_range(range);
                let b = if back {
                    b.src_stage_mask(stage).src_access_mask(access).dst_stage_mask(compute).dst_access_mask(vk::AccessFlags2::SHADER_READ).old_layout(target).new_layout(read)
                } else {
                    b.src_stage_mask(compute).src_access_mask(vk::AccessFlags2::NONE).dst_stage_mask(stage).dst_access_mask(access).old_layout(vk::ImageLayout::UNDEFINED).new_layout(target)
                };
                let b = [b.src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
                unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
            }
        };
        unsafe {
            move_all(false);
            let clear = |view, layout| {
                vk::RenderingAttachmentInfo::default().image_view(view).image_layout(layout).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE)
            };
            let targets = [0, 1].map(|i| clear(self.scratch[i].view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL));
            let far = clear(self.scratch[2].view, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
            d.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(side).layer_count(1).color_attachments(&targets).depth_attachment(&far));
            d.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: self.side as f32, height: self.side as f32, min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor(cb, 0, &[side]);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[self.set], &[]);
            for pipeline in [self.limbs, self.leaves] {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                for (i, (bake, tree, _)) in jobs.iter().enumerate() {
                    let push = DrawPush { trees, bakes, bake: i as u32, pad: 0 };
                    d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::bytes_of(&push));
                    let count = if pipeline == self.limbs { tree.piece_count } else { tree.cards() / bake.leaf_step };
                    d.cmd_draw(cb, 4, count, 0, 0);
                }
            }
            d.cmd_end_rendering(cb);
            move_all(true);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.resolve);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.resolve_layout, 0, &[self.set], &[]);
            for (bake, _, tile) in jobs {
                let side = self.side as f32;
                let corner = |middle: f32, scale: f32| (((middle + 1.0 - scale.abs()) * 0.5 * side).round()) as i32;
                let push = ResolvePush {
                    from: [corner(bake.rect[2], bake.rect[0]), corner(bake.rect[3], bake.rect[1])],
                    to: tile.at.map(|v| v as i32),
                    size: tile.size.map(|v| v as i32),
                    fine: FINE as i32,
                };
                d.cmd_push_constants(cb, self.resolve_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                d.cmd_dispatch(cb, tile.size[0].div_ceil(8), tile.size[1].div_ceil(8), 1);
            }
        }
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        let d = &gpu.device;
        unsafe {
            for p in [self.limbs, self.leaves, self.resolve] {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_pipeline_layout(self.resolve_layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            for s in self.sampler {
                d.destroy_sampler(s, None);
            }
        }
        for image in &mut self.scratch {
            gpu.destroy_image(image);
        }
    }
}

fn create_depth(gpu: &Gpu, side: u32) -> Result<Image> {
    create_array(gpu, side, 1, 1, DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED, "live scratch depth")
}

/// An image with layers, or with depth, which `Gpu::create_image` has not.
pub fn create_array(gpu: &Gpu, side: u32, mips: u32, layers: u32, format: vk::Format, usage: vk::ImageUsageFlags, name: &str) -> Result<Image> {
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
pub fn halve(texels: &[u8], n: usize) -> Vec<u8> {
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

fn draw_pipeline(gpu: &Gpu, layout: vk::PipelineLayout, vertex: &[u8], fragment: &[u8]) -> Result<vk::Pipeline> {
    let d = &gpu.device;
    let modules = [gpu.shader_module(vertex)?, gpu.shader_module(fragment)?];
    let stages = [(vk::ShaderStageFlags::VERTEX, modules[0]), (vk::ShaderStageFlags::FRAGMENT, modules[1])]
        .map(|(stage, module)| vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main"));
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::LESS);
    let all = vk::ColorComponentFlags::RGBA;
    let targets = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(all); 2];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&targets);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
    let formats = [ALBEDO, NORMAL];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(DEPTH);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    unsafe {
        let made = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|e| e.1).context("a pipeline that draws living trees")?[0];
        for m in modules {
            d.destroy_shader_module(m, None);
        }
        Ok(made)
    }
}

/// Copies what the processor has made into a buffer that the graphics card reads directly.
pub fn fill(buffer: &mut Buffer, offset: usize, bytes: &[u8]) {
    buffer.mapped()[offset..offset + bytes.len()].copy_from_slice(bytes);
}
