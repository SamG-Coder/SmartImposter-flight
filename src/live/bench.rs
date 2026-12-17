//! `--live-bench`: how long it takes to grow and bake living trees, and a sheet of them to look at.

use super::bake::{fill, BakeRecord, Baker, Tile};
use super::merge::{Detail, Merge, TreeRecord};
use super::treegen::Foliage;
use super::geometry::{Builder, Job, Part};
use super::pictures::Pictures;
use super::treegen::{tree_species, Grower, Recipe};
use crate::gpu::{Gpu, Image};
use anyhow::Result;
use ash::vk;
use glam::Vec3;
use gpu_allocator::MemoryLocation;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const SIDE: u32 = 4096; // of the scratch picture
const TREES: usize = 1024;

/// Runs `work(i)` for every number below `count` on all cores and returns the results in order.
pub fn on_all_cores<T: Send, S>(count: usize, start: impl Fn() -> S + Sync, work: impl Fn(&mut S, usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let mut all: Vec<(usize, T)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let (mut state, mut mine) = (start(), Vec::new());
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            return mine;
                        }
                        mine.push((i, work(&mut state, i)));
                    }
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("a worker failed")).collect()
    });
    all.sort_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, v)| v).collect()
}

pub fn run(gpu: &Gpu, sheet: Option<&str>) -> Result<()> {
    let species = tree_species();
    let start = Instant::now();
    let mut pictures = Pictures::new(gpu, &species, 256)?;
    println!("pictures of {} species painted in {:.2} s", species.len(), start.elapsed().as_secs_f32());

    let start = Instant::now();
    let grow = |count: usize, detail: Detail| {
        on_all_cores(
            count,
            || Grower::new().expect("no memory for a skeleton"),
            |grower, i| -> Result<(TreeRecord, Vec<u8>, Foliage)> {
                let number = i * 7 % species.len();
                let mut recipe = Recipe::new(&species[number])?;
                recipe.set(c"seed", (1 + i * 7919 % 99991) as f64)?;
                let grown = grower.grow(&recipe)?;
                let mut merge = Merge::default();
                merge.clear(detail);
                merge.add(&grown, grown.bark, glam::Vec3::ZERO, number as u32, detail);
                let mut bytes = vec![0; merge.sizes().0 + merge.sizes().1];
                let (stay, pass) = bytes.split_at_mut(merge.sizes().0);
                let record = merge.write(stay, pass);
                Ok((record, bytes, grown.foliage))
            },
        )
        .into_iter()
        .collect::<Result<Vec<_>>>()
    };
    let grown = grow(TREES, Detail::FULL)?;
    let foliages: Vec<Foliage> = grown.iter().map(|g| g.2).collect();
    let seconds = start.elapsed().as_secs_f64();
    let bytes: usize = grown.iter().map(|g| g.1.len()).sum();
    println!(
        "{TREES} skeletons in {:.1} ms: {:.0} a second, {:.0} KB each",
        seconds * 1000.0,
        TREES as f64 / seconds,
        bytes as f64 / TREES as f64 / 1024.0
    );

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    let mut skeletons = gpu.create_buffer((bytes + 8 * TREES) as u64, usage, MemoryLocation::CpuToGpu, "live skeletons")?;
    let mut trees = Vec::new();
    let mut at = 0;
    let start = Instant::now();
    for (record, bytes, _) in &grown {
        fill(&mut skeletons, at, bytes);
        trees.push(record.at(skeletons.addr + at as u64, 0));
        at = (at + bytes.len()).next_multiple_of(8);
    }
    println!("copied to the graphics card in {:.1} ms", start.elapsed().as_secs_f64() * 1000.0);
    let mut records = gpu.create_buffer(std::mem::size_of_val(&trees[..]) as u64, usage, MemoryLocation::CpuToGpu, "live trees")?;
    fill(&mut records, 0, bytemuck::cast_slice(&trees));
    let mut bake_list = gpu.create_buffer((TREES * std::mem::size_of::<BakeRecord>()) as u64, usage, MemoryLocation::CpuToGpu, "live bakes")?;

    let storage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED;
    let mut into = [
        gpu.create_image(SIDE, SIDE, 1, vk::Format::R8G8B8A8_UNORM, storage, "live albedo")?,
        gpu.create_image(SIDE, SIDE, 1, vk::Format::R8G8B8A8_UNORM, storage, "live normal")?,
        gpu.create_image(SIDE, SIDE, 1, vk::Format::R16G16_UNORM, storage, "live depth")?,
    ];
    gpu.one_time(|cb| {
        for image in &into {
            let (none, all) = (vk::PipelineStageFlags2::NONE, vk::PipelineStageFlags2::ALL_COMMANDS);
            gpu.image_barrier(cb, image.raw, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, none, vk::AccessFlags2::NONE, all, vk::AccessFlags2::SHADER_WRITE);
        }
    })?;
    let mut baker = Baker::new(gpu, SIDE, &pictures, [&into[0], &into[1], &into[2]])?;
    let d = &gpu.device;
    let queries = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)? };

    geometry(gpu, &grow, &pictures, queries)?;

    println!("\n  height   trees   a tree   10,000 a second, per 60 fps frame   leaves");
    let toward = Vec3::new(0.35, 0.25, 0.9).normalize();
    for height in [24u32, 32, 48, 64, 96, 128, 192, 256, 384, 512] {
        let mut bakes = Vec::new();
        let mut tiles = Vec::new();
        let (mut x, mut y, mut row) = (0, 0, 0);
        for (i, _) in trees.iter().enumerate() {
            let (bake, size) = BakeRecord::new(&foliages[i], i as u32, toward, height);
            if x + size[0] > SIDE {
                (x, y, row) = (0, y + row, 0);
            }
            tiles.push(Tile { at: [x, y], size });
            x += size[0];
            row = row.max(size[1]);
            bakes.push(bake);
        }
        let count = baker.arrange(&mut bakes, &tiles);
        fill(&mut bake_list, 0, bytemuck::cast_slice(&bakes[..count]));
        let jobs: Vec<_> = (0..count).map(|i| (bakes[i], trees[i], tiles[i])).collect();
        let mut best = f64::MAX;
        for _ in 0..12 {
            gpu.one_time(|cb| unsafe {
                d.cmd_reset_query_pool(cb, queries, 0, 2);
                d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, queries, 0);
                baker.record(gpu, cb, records.addr, bake_list.addr, &jobs);
                d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, queries, 1);
            })?;
            let mut t = [0u64; 2];
            unsafe { d.get_query_pool_results(queries, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
            best = best.min((t[1] - t[0]) as f64 * gpu.timestamp_period as f64 / 1e6);
        }
        let leaves: u32 = jobs.iter().map(|(b, t, _)| (t.spray_leaves + t.leaf_count) / b.leaf_step).sum();
        let each = best / count as f64;
        println!("  {height:>4}     {count:>4}   {:>6.1} us   {:>6.2} ms {:>38}", each * 1000.0, each * 10000.0 / 60.0, leaves as usize / count);
        if let Some(prefix) = sheet {
            if height == 64 || height == 256 {
                save(gpu, &into[0], &format!("{prefix}_{height}.png"), true)?;
                save(gpu, &into[1], &format!("{prefix}_{height}_normal.png"), false)?;
            }
        }
    }
    unsafe {
        d.device_wait_idle()?;
        d.destroy_query_pool(queries, None);
    }
    baker.destroy(gpu);
    pictures.destroy(gpu);
    for image in &mut into {
        gpu.destroy_image(image);
    }
    for buffer in [&mut skeletons, &mut records, &mut bake_list] {
        gpu.destroy_buffer(buffer);
    }
    Ok(())
}

/// How long the card takes to build real 3D trees, and how much memory they need.
fn geometry(gpu: &Gpu, grow: &dyn Fn(usize, Detail) -> Result<Vec<(TreeRecord, Vec<u8>, Foliage)>>, pictures: &Pictures, queries: vk::QueryPool) -> Result<()> {
    const COUNT: usize = 48;
    let d = &gpu.device;
    let mut builder = Builder::new(gpu, pictures.masks.map)?;
    println!("\n  real 3D trees, {COUNT} at a time");
    println!("  built for  what                     pieces          laid out      built      million a second        memory   compacted");
    let fast = [(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE, "tracing"), (vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD, "speed  ")];
    let sizes_pool = unsafe {
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(COUNT as u32);
        d.create_query_pool(&info, None)?
    };
    for (pixel, columns) in [(0.0, 3), (0.04, 2), (0.16, 2), (0.32, 2), (0.64, 2), (1.28, 2)] {
        let grown = grow(COUNT, Detail { pixel, leaf_pixels: 1.5, columns, whole: true })?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let mut skeletons = gpu.create_buffer(grown.iter().map(|g| g.1.len() as u64 + 8).sum(), usage, MemoryLocation::CpuToGpu, "bench skeletons")?;
        let mut trees = Vec::new();
        let mut at = 0;
        for (record, bytes, _) in &grown {
            fill(&mut skeletons, at, bytes);
            trees.push(record.at(skeletons.addr + at as u64, 0));
            at = (at + bytes.len()).next_multiple_of(8);
        }
        let mut list = gpu.create_buffer(std::mem::size_of_val(&trees[..]) as u64, usage, MemoryLocation::CpuToGpu, "bench records")?;
        fill(&mut list, 0, bytemuck::cast_slice(&trees));
        let records = list.addr;
        for (part, (flag, name)) in [Part::Limbs, Part::Leaves].into_iter().flat_map(|p| fast.map(|f| (p, f))) {
            builder.flags = flag | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
            let align = |v: u64| v.next_multiple_of(256);
            let sizes: Vec<_> = trees[..COUNT].iter().map(|t| builder.sizes(gpu, t, part)).collect();
            let total = |f: &dyn Fn(usize) -> u64| (0..COUNT).map(|i| align(f(i))).sum::<u64>();
            let memory = total(&|i| sizes[i].0);
            let mut store = gpu.create_buffer(memory, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, MemoryLocation::GpuOnly, "bench trees")?;
            let mut scratch = gpu.create_buffer(total(&|i| sizes[i].1) + 256, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::GpuOnly, "bench scratch")?;
            let input = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
            let mut corners = gpu.create_buffer(total(&|i| part.bytes(&trees[i])) + 256, input, MemoryLocation::GpuOnly, "bench corners")?;
            let (mut at, mut work, mut corner) = (0, align(scratch.addr), corners.addr);
            let mut jobs = Vec::new();
            for (i, tree) in trees[..COUNT].iter().enumerate() {
                let (into, _) = crate::accel::create_accel_in(gpu, store.raw, at, sizes[i].0, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)?;
                jobs.push(Job { mesh: None, number: i as u32, tree: *tree, part, corners: corner, scratch: work, into });
                at += align(sizes[i].0);
                work += align(sizes[i].1);
                corner += align(part.bytes(tree));
            }
            let mut best = [f64::MAX; 2];
            for _ in 0..8 {
                let mut lay = [0u64; 2];
                let mut build = [0u64; 2];
                let all = vk::PipelineStageFlags2::ALL_COMMANDS;
                let time = |cb, i| unsafe { d.cmd_write_timestamp2(cb, all, queries, i) };
                for (which, t) in [(0, &mut lay), (1, &mut build)] {
                    gpu.one_time(|cb| {
                        unsafe { d.cmd_reset_query_pool(cb, queries, 0, 2) };
                        time(cb, 0);
                        if which == 0 {
                            builder.record_cards(gpu, cb, records, &jobs);
                        } else {
                            builder.record_builds(gpu, cb, &jobs);
                        }
                        time(cb, 1);
                    })?;
                    unsafe { d.get_query_pool_results(queries, 0, t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
                }
                for (best, t) in best.iter_mut().zip([lay, build]) {
                    *best = best.min((t[1] - t[0]) as f64 * gpu.timestamp_period as f64 / 1e3 / COUNT as f64);
                }
            }
            let mut compacted = vec![0u64; COUNT];
            gpu.one_time(|cb| unsafe {
                d.cmd_reset_query_pool(cb, sizes_pool, 0, COUNT as u32);
                let built: Vec<_> = jobs.iter().map(|j| j.into).collect();
                gpu.accel_fn.cmd_write_acceleration_structures_properties(cb, &built, vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, sizes_pool, 0);
            })?;
            unsafe { d.get_query_pool_results(sizes_pool, 0, &mut compacted, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
            let mean = |f: &dyn Fn(usize) -> u64| (0..COUNT).map(f).sum::<u64>() as f64 / COUNT as f64;
            let pieces = mean(&|i| part.count(&trees[i]) as u64);
            let what = match part {
                Part::Limbs => "limbs".into(),
                Part::Leaves => format!("{:.0} {} leaves", mean(&|i| trees[i].cards() as u64), if columns == 3 { "folded" } else { "flat" }),
            };
            println!(
                "  {name}   {what:<22} {pieces:>8.0} {:>15.1} us {:>7.0} us {:>15.0} {:>13.2} MB {:>8.2} MB",
                best[0], best[1], pieces / best[1],
                mean(&|i| sizes[i].0) / 1048576.0, mean(&|i| compacted[i]) / 1048576.0
            );
            for job in jobs {
                unsafe { gpu.accel_fn.destroy_acceleration_structure(job.into, None) };
            }
            for b in [&mut store, &mut scratch, &mut corners] {
                gpu.destroy_buffer(b);
            }
        }
        gpu.destroy_buffer(&mut skeletons);
        gpu.destroy_buffer(&mut list);
    }
    unsafe { d.destroy_query_pool(sizes_pool, None) };
    builder.destroy(gpu);
    Ok(())
}

/// Writes an image as a PNG. `is_root`: it holds the square roots of linear colours.
fn save(gpu: &Gpu, image: &Image, path: &str, is_root: bool) -> Result<()> {
    let bytes = image.width as u64 * image.height as u64 * 4;
    let mut host = gpu.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu, "sheet")?;
    let region = vk::BufferImageCopy {
        image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
        image_extent: vk::Extent3D { width: image.width, height: image.height, depth: 1 },
        ..Default::default()
    };
    gpu.one_time(|cb| unsafe {
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        gpu.memory_barrier(cb, all, vk::AccessFlags2::SHADER_WRITE, all, vk::AccessFlags2::TRANSFER_READ);
        gpu.device.cmd_copy_image_to_buffer(cb, image.raw, vk::ImageLayout::GENERAL, host.raw, &[region]);
    })?;
    let mut texels = host.mapped()[..bytes as usize].to_vec();
    if is_root {
        for (i, c) in texels.iter_mut().enumerate() {
            if i % 4 != 3 {
                let linear = (*c as f32 / 255.0).powi(2);
                *c = (linear.powf(1.0 / 2.2) * 255.0) as u8;
            }
        }
    }
    for p in texels.chunks_mut(4) {
        p[3] = 255;
    }
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(path)?), image.width, image.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&texels)?;
    gpu.destroy_buffer(&mut host);
    println!("  wrote {path}");
    Ok(())
}
