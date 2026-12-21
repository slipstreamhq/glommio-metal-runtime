//! Ready-made [`MetalHeapHooks`](crate::boot::MetalHeapHooks) adapter wired to
//! `glommio-metal-shardheap` (`ShardAlloc`) so bare-metal applications do not
//! repeat per-app heap hook boilerplate.

#[cfg(any(target_os = "none", target_os = "uefi"))]
use glommio_metal_hal::{
    DirectMapFrameProvider, addr::DirectMapOffset, frame_alloc::PhysFrameAllocator,
    tsc::TscCalibration,
};
#[cfg(any(target_os = "none", target_os = "uefi"))]
use glommio_metal_shardheap::{
    install as install_shardheap, install_clock as install_shardheap_clock, shardheap::ShardAlloc,
    with_frame_provider,
};

#[cfg(any(target_os = "none", target_os = "uefi"))]
use crate::boot::MetalHeapHooks;

/// Connects `glommio-metal-shardheap` (`ShardAlloc`) directly to
/// [`crate::boot::MetalEarlyBoot::enter_uefi`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ShardHeapHooks;

#[cfg(any(target_os = "none", target_os = "uefi"))]
impl MetalHeapHooks for ShardHeapHooks {
    unsafe fn install_heap(
        self,
        frames: PhysFrameAllocator<&'static mut [u64]>,
        direct_map: DirectMapOffset,
    ) {
        // SAFETY: Forwarded directly from `MetalEarlyBoot::enter_uefi` with identity-mapped RAM.
        unsafe { install_shardheap(frames, direct_map, None) };
    }

    fn with_frame_provider<R>(
        self,
        f: impl FnOnce(&mut DirectMapFrameProvider<'_, &'static mut [u64]>) -> R,
    ) -> R {
        with_frame_provider(f).expect("shardheap frame provider installed")
    }

    fn install_clock(self, cal: TscCalibration, boot_tsc: u64) {
        let _ = install_shardheap_clock(cal, boot_tsc);
    }

    fn park_current_core(self) {
        ShardAlloc::park_current_core();
    }
}
