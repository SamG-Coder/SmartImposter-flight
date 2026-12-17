//! Memory for things that come and go all the time: one large buffer, handed out in pieces.

use crate::gpu::{Buffer, Gpu};
use anyhow::Result;
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::collections::BTreeMap;

const GRAIN: u64 = 256; // what acceleration structures ask for

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Span {
    pub offset: u64,
    pub size: u64,
}

/// The free pieces of something `size` bytes long, by where they begin and by how long they are.
pub struct Spans {
    by_offset: BTreeMap<u64, u64>,
    by_size: std::collections::BTreeSet<(u64, u64)>,
    pub used: u64,
    pub size: u64,
}

impl Spans {
    pub fn new(size: u64) -> Self {
        Self { by_offset: [(0, size)].into(), by_size: [(size, 0)].into(), used: 0, size }
    }

    /// The smallest free piece that is long enough.
    pub fn take(&mut self, size: u64) -> Option<Span> {
        let size = size.next_multiple_of(GRAIN).max(GRAIN);
        let &(length, offset) = self.by_size.range((size, 0)..).next()?;
        self.by_size.remove(&(length, offset));
        self.by_offset.remove(&offset);
        if length > size {
            self.by_offset.insert(offset + size, length - size);
            self.by_size.insert((length - size, offset + size));
        }
        self.used += size;
        Some(Span { offset, size })
    }

    pub fn give(&mut self, span: Span) {
        if span.size == 0 {
            return;
        }
        self.used -= span.size;
        let (mut offset, mut size) = (span.offset, span.size);
        if let Some((&before, &length)) = self.by_offset.range(..offset).next_back() {
            if before + length == offset {
                self.by_offset.remove(&before);
                self.by_size.remove(&(length, before));
                (offset, size) = (before, size + length);
            }
        }
        if let Some(&length) = self.by_offset.get(&(offset + size)) {
            self.by_offset.remove(&(offset + size));
            self.by_size.remove(&(length, offset + size));
            size += length;
        }
        self.by_offset.insert(offset, size);
        self.by_size.insert((size, offset));
    }
}

pub struct Pool {
    pub buffer: Buffer,
    pub spans: Spans,
}

impl Pool {
    pub fn new(gpu: &Gpu, size: u64, usage: vk::BufferUsageFlags, location: MemoryLocation, name: &str) -> Result<Self> {
        Ok(Self { buffer: gpu.create_buffer(size, usage, location, name)?, spans: Spans::new(size) })
    }
}

/// Memory that is used up from the front and is all free again a frame later.
pub struct Arena {
    pub buffer: Buffer,
    start: u64,
    at: u64,
    end: u64,
}

impl Arena {
    pub fn new(gpu: &Gpu, size: u64, usage: vk::BufferUsageFlags, name: &str) -> Result<Self> {
        let buffer = gpu.create_buffer(size, usage, MemoryLocation::GpuOnly, name)?;
        let start = buffer.addr.next_multiple_of(GRAIN);
        let end = buffer.addr + size;
        Ok(Self { buffer, start, at: start, end })
    }
    pub fn clear(&mut self) {
        self.at = self.start;
    }
    /// An address, if there is room.
    pub fn take(&mut self, size: u64) -> Option<u64> {
        let here = self.at;
        let next = (here + size).next_multiple_of(GRAIN);
        (next <= self.end).then(|| {
            self.at = next;
            here
        })
    }
    pub fn left(&self) -> u64 {
        self.end - self.at
    }
}

/// Copies what the processor has made into a buffer that the graphics card reads directly.
pub fn fill(buffer: &mut Buffer, offset: usize, bytes: &[u8]) {
    buffer.mapped()[offset..offset + bytes.len()].copy_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_never_overlap_and_all_come_back() {
        let mut spans = Spans::new(1 << 20);
        let mut held: Vec<Span> = Vec::new();
        let mut random = 7u64;
        for _ in 0..20_000 {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if random >> 63 == 0 || held.is_empty() {
                if let Some(s) = spans.take((random >> 40) % 9000 + 1) {
                    assert!(held.iter().all(|h| h.offset + h.size <= s.offset || s.offset + s.size <= h.offset));
                    held.push(s);
                }
            } else {
                spans.give(held.swap_remove((random >> 33) as usize % held.len()));
            }
        }
        for s in held {
            spans.give(s);
        }
        assert_eq!((spans.used, spans.by_offset.len(), spans.by_size.len()), (0, 1, 1));
    }
}
