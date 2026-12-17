//! `--live-check`: do the shaders put leaves where TreeGen puts them? Grows trees both ways and compares the corners.

use super::bake::{fill, pack, packed_size, Detail};
use super::bench::on_all_cores;
use super::treegen::{leaf_cards, tree_species, Grower, Recipe, Spray};
use crate::gpu::Gpu;
use anyhow::Result;
use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use gpu_allocator::MemoryLocation;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Corner {
    at: [f32; 3],
    uv: [f32; 2],
    colour: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Push {
    trees: u64,
    corners: u64,
    tree: u32,
    pad: u32,
}

pub fn run(gpu: &Gpu) -> Result<()> {
    let species = tree_species();
    let all = on_all_cores(
        species.len(),
        || Grower::new().expect("no memory for a skeleton"),
        |grower, i| -> Result<_> {
            let mut recipe = Recipe::new(&species[i])?;
            recipe.set(c"resolution", 0.0)?;
            recipe.set_text(c"detail", c"balanced")?;
            recipe.set(c"seed", (i * 31 + 5) as f64)?;
            let grown = grower.grow(&recipe)?;
            let mut bytes = vec![0; packed_size(&grown, Detail::FULL)];
            let record = pack(&grown, 0, Detail::FULL, &mut bytes);
            let sprays: Vec<Spray> = grown.sprays.to_vec();
            let has_autumn = sprays.iter().any(|s| s.colour[0] != s.colour[1]);
            Ok((record, bytes, sprays, has_autumn, leaf_cards(&recipe)?))
        },
    )
    .into_iter()
    .collect::<Result<Vec<_>>>()?;

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let d = &gpu.device;
    let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: std::mem::size_of::<Push>() as u32 }];
    let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)? };
    let module = gpu.shader_module(include_bytes!(concat!(env!("OUT_DIR"), "/live_check.comp.spv")))?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let pipeline = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(|e| e.1)?[0];

    let (mut compared, mut trees, mut skipped) = (0usize, 0, Vec::new());
    let mut worst = [(0.0f32, String::new()), (0.0, String::new()), (0.0, String::new())];
    for (i, (record, bytes, sprays, has_autumn, mesh)) in all.iter().enumerate() {
        // Fans, flowers on stalks and the like are meshes of their own, which leaves are not counted in.
        let cards = (record.spray_leaves + record.leaf_count) as usize;
        if record.spray_leaves == 0 || mesh.positions.len() != cards * 18 {
            skipped.push(species[i].as_str());
            continue;
        }
        let mut skeleton = gpu.create_buffer(bytes.len() as u64, usage, MemoryLocation::CpuToGpu, "check skeleton")?;
        fill(&mut skeleton, 0, bytes);
        let mut tree = gpu.create_buffer(std::mem::size_of_val(record) as u64, usage, MemoryLocation::CpuToGpu, "check tree")?;
        fill(&mut tree, 0, bytemuck::bytes_of(&record.at(skeleton.addr)));
        let count = record.spray_leaves as usize * 4;
        let mut corners = gpu.create_buffer((count * std::mem::size_of::<Corner>()) as u64, usage, MemoryLocation::GpuToCpu, "check corners")?;
        gpu.one_time(|cb| unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            let push = Push { trees: tree.addr, corners: corners.addr, tree: 0, pad: 0 };
            d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
            d.cmd_dispatch(cb, record.spray_leaves.div_ceil(64), 1, 1);
        })?;
        let got: Vec<Corner> = bytemuck::cast_slice(&corners.mapped()[..count * std::mem::size_of::<Corner>()]).to_vec();
        let mut at = 0;
        let mut wrong = [0usize; 3];
        let mut all_off = Vec::new();
        let mut printed = 0;
        for s in sprays {
            for leaf in 0..s.leaf_count as usize {
                for c in 0..4 {
                    // a card has three corners below and three above
                    let v = (s.first_leaf as usize + leaf) * 6 + [0, 2, 3, 5][c];
                    let three = |list: &[f32]| Vec3::from_slice(&list[v * 3..v * 3 + 3]);
                    let g = got[at];
                    at += 1;
                    let off = [
                        Vec3::from(g.at).distance(three(&mesh.positions)) / record.foliage.height,
                        (g.uv[0] - mesh.uvs[v * 2]).abs().max((g.uv[1] - mesh.uvs[v * 2 + 1]).abs()),
                        if *has_autumn { 0.0 } else { colour_off(g.colour.into(), three(&mesh.colours)) },
                    ];
                    all_off.push(off[0]);
                    if off[0] > 1e-3 && printed < 12 && ["Orchid Tree", "Radiata Pine", "Lancewood", "Silver Wattle"].contains(&species[i].as_str()) {
                        printed += 1;
                        println!("{} {c} off {:?} leaf {leaf} of {} number {} tile {:?} want {:?} flags {} size {}", species[i], (Vec3::from(g.at) - three(&mesh.positions)).to_array(), s.leaf_count, s.first_leaf, g.uv, &mesh.uvs[v * 2..v * 2 + 2], record.foliage.flags, record.foliage.length);
                    }
                    for ((worst, wrong), off) in worst.iter_mut().zip(&mut wrong).zip(off) {
                        *wrong += !(off < 3e-5) as usize;
                        if off > worst.0 || off.is_nan() {
                            *worst = (off, species[i].clone());
                        }
                    }
                    compared += 1;
                }
            }
        }
        trees += 1;
        if wrong != [0; 3] {
            all_off.sort_by(f32::total_cmp);
            let part = |share: f64| all_off[((all_off.len() - 1) as f64 * share) as usize];
            println!(
                "  {}: of {count} corners {} in a wrong place (half below {:.6}, 99% below {:.6}, all below {:.6} of the height), {} in a wrong picture, {} in a wrong hue",
                species[i], wrong[0], part(0.5), part(0.99), part(1.0), wrong[1], wrong[2]
            );
        }
        for b in [&mut skeleton, &mut tree, &mut corners] {
            gpu.destroy_buffer(b);
        }
    }
    println!("{compared} corners of leaves on {trees} trees, each of its own kind, compared with TreeGen's own meshes");
    println!("  farthest from its place: {:.7} of the tree's height ({})", worst[0].0, worst[0].1);
    println!("  farthest in the picture: {:.7} ({})", worst[1].0, worst[1].1);
    println!("  farthest in hue: {:.5} ({})", worst[2].0, worst[2].1);
    println!("  not comparable, {} kinds: {}", skipped.len(), skipped.join(", "));
    unsafe {
        d.destroy_pipeline(pipeline, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
    }
    Ok(())
}

/// Meshes have the light inside the crown multiplied into their colours in detail, skeletons only by spray: compare
/// hues.
fn colour_off(a: Vec3, b: Vec3) -> f32 {
    (a / a.max_element().max(1e-6) - b / b.max_element().max(1e-6)).abs().max_element()
}
