// SPDX-License-Identifier: GPL-2.0-only

//! Per-VM virtual address space with single-lock, single-TLBI batched VM_BIND
//! and lockless atomic read-only status page updates.
//!
//! Concurrency invariant: ZERO global device lock on VM_BIND. Each VM owns its
//! own `Mutex<VmInner>` and `PgTable`, so concurrent clients bind completely
//! in parallel.

#![allow(dead_code)]

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use kernel::bindings;
use kernel::device::{Bound, Device};
use kernel::dma_fence::{Fence, FenceContexts, RawDmaFence};
use kernel::drm::gem::{BaseObject, IntoGEMObject};
use kernel::prelude::*;
use kernel::sync::aref::ARef;
use kernel::sync::{new_mutex, Arc, Mutex};
use kernel::uapi;

use crate::abi::{put_u32, put_u64};
use crate::chip::{ChipSpec, PAGE_SIZE};
use crate::driver::AuroraDrmDevice;
use crate::fence::{AuroraFenceData, StampSlot};
use crate::fw::{
    ClassicRenderPipe, Firmware, FwObj, CL_R_FS_FW_STAMP_OFF, CL_R_FS_QSTATE_OFF,
    CL_R_FS_USER_STAMP_OFF, CL_R_TA_QSTATE_OFF, CL_R_TA_USER_STAMP_OFF,
};
use crate::gem::{self, AuroraBo};
use crate::shim;
use crate::uat::{PgTable, Uat, PTE_GPU_SHARED_RW};

const DEFAULT_KERNEL_HOLE_START: u64 = 0x70_0000_0000;
const DEFAULT_KERNEL_HOLE_END: u64 = 0x71_0000_0000;

const COMPUTE_POOL_BYTES: usize = 0x0200_0000; /* 32 MiB */
const COMPUTE_STATE_BYTES: usize = 0x0002_0000; /* 128 KiB (8192 x 8 B seeds) */
const COMPUTE_LIST_BYTES: usize = 0x0000_4000; /* 16 KiB (16 x 64 B rows) */
const COMPUTE_PREEMPT_BYTES: usize = 0x0000_4000;
const COMPUTE_AUX_BYTES: usize = 0x0000_4000;
const COMPUTE_CTX_STORE_BYTES: usize = 0x0004_0000; /* 256 KiB */

pub(crate) const CLASSIC_RENDER_SLOTS: usize = 12;
pub(crate) const CLASSIC_TPC_BYTES: usize = 0x0020_0000; /* 2 MiB */
pub(crate) const CLASSIC_TILEMAP_BYTES: usize = 0x0010_0000; /* 1 MiB */
const PB_HEAP_BLOCKS: u32 = 512; /* 64 MiB (512 x 128 KiB blocks = 2048 x 32 KiB pages) */
const PB_HEAP_BYTES: usize = (PB_HEAP_BLOCKS as usize) * 0x20000;
const PB_HEAP_GVA: u64 = 0x70_c000_0000;
const R_POOL_GVA: u64 = 0x70_1000_0000;
const R_STATE_GVA: u64 = 0x70_1200_0000;
const R_LIST_GVA: u64 = 0x70_1202_0000;
const R_AUX_GVA: u64 = 0x70_1203_0000;
const R_PB_PAGES_GVA: u64 = 0x70_1204_0000;
const R_PASS_BASE_GVA: u64 = 0x70_2000_0000;
const R_PASS_STRIDE_GVA: u64 = 0x0080_0000;

#[derive(Copy, Clone)]
pub(crate) struct ClassicRenderAcquire {
    pub(crate) uma_mgr_fw: u64,
    pub(crate) uma_aux_fw: [u64; 2],
    pub(crate) uma_gpu: u64,
    pub(crate) pb_mgr_fw: u64,
    pub(crate) pb_init_blocks: u32,
    pub(crate) parameter_id: u32,
    pub(crate) uma_submitted: u64,
    pub(crate) init_buffer: bool,
    pub(crate) scene_cpu: *mut u8,
    pub(crate) scene_fw: u64,
    pub(crate) tpc_gva: u64,
    pub(crate) tpc_fw: u64,
    pub(crate) tilemap_gva: u64,
    pub(crate) heap_gva: u64,
    pub(crate) scene_user_gva: u64,
    pub(crate) scene_list_gva: u64,
    pub(crate) scratch_fw: u64,
    pub(crate) pre_gva: [u64; 3],
    pub(crate) aux_gva: u64,
}

struct ClassicRenderPassSlot {
    _pre0_bo: ARef<AuroraBo>,
    _pre1_bo: ARef<AuroraBo>,
    _pre2_bo: ARef<AuroraBo>,
    _heap_meta_bo: ARef<AuroraBo>,
    _aux_bo: ARef<AuroraBo>,
    _scene_list_bo: ARef<AuroraBo>,
    _tpc_bo: ARef<AuroraBo>,
    _tilemap_bo: ARef<AuroraBo>,
    scene_user_fw: FwObj,
    scene_fw: FwObj,
    tpc_fw: u64,
    tpc_gva: u64,
    tilemap_gva: u64,
    heap_gva: u64,
    scene_user_gva: u64,
    scene_list_gva: u64,
    pre_gva: [u64; 3],
    aux_gva: u64,
}

struct ClassicRenderPool {
    fw: Arc<Firmware>,
    _pb_heap_bo: ARef<AuroraBo>,
    _uma_pool_bo: ARef<AuroraBo>,
    _uma_state_bo: ARef<AuroraBo>,
    _uma_list_bo: ARef<AuroraBo>,
    uma_aux_fw: FwObj,
    uma_desc_fw: FwObj,
    uma_submitted_fw: FwObj,
    pb_pages_fw: FwObj,
    _pb_blocks_fw: FwObj,
    _pb_ring_fw: FwObj,
    _pb_counter_fw: FwObj,
    pb_mgr_fw: FwObj,
    parameter_id: u32,
    uma_submitted: AtomicU64,
    last_reset_gen: AtomicU64,
    counter_lock: AtomicBool,
    init_submitted: AtomicBool,
    slots: KVec<ClassicRenderPassSlot>,
}

#[derive(Copy, Clone)]
pub(crate) struct ClassicComputePoolRefs {
    pub(crate) pool_state_gva: u64,
    pub(crate) page_list_gva: u64,
    pub(crate) preempt_gva: u64,
    pub(crate) aux_gva: u64,
    pub(crate) context_store_gva: u64,
    pub(crate) aux_fw: u64,
    pub(crate) descriptor_fw: u64,
    pub(crate) counter_fw: u64,
    pub(crate) its_fw: u64,
    pub(crate) uma_slot: u32,
    pub(crate) submitted: u64,
}

struct ClassicComputePool {
    fw: Arc<Firmware>,
    _pool_bo: ARef<AuroraBo>,
    _pool_state_bo: ARef<AuroraBo>,
    _page_list_bo: ARef<AuroraBo>,
    _preempt_bo: ARef<AuroraBo>,
    _context_store_bo: ARef<AuroraBo>,
    aux_fw: FwObj,
    descriptor_fw: FwObj,
    counter_fw: FwObj,
    its_fw: FwObj,
    pool_state_gva: u64,
    page_list_gva: u64,
    preempt_gva: u64,
    aux_gva: u64,
    context_store_gva: u64,
    uma_slot: u32,
    submitted: AtomicU64,
    counter_lock: AtomicBool,
}

pub(crate) struct VmMapping {
    pub(crate) va: u64,
    pub(crate) size: u64,
    pub(crate) bo_offset: u64,
    pub(crate) _bo: Option<ARef<AuroraBo>>,
}

pub(crate) struct VmClassicRenderState {
    pub(crate) fw: Arc<Firmware>,
    pub(crate) pipe: KBox<ClassicRenderPipe>,
    pub(crate) stamp_slot: Arc<StampSlot>,
}

struct VmInner {
    pt: PgTable,
    mappings: KVec<VmMapping>,
    classic_compute: Option<KBox<ClassicComputePool>>,
    classic_render: Option<KBox<ClassicRenderPool>>,
}

#[pin_data(PinnedDrop)]
pub(crate) struct Vm {
    pub(crate) id: u32,
    pub(crate) asid: u32,
    pub(crate) kernel_start: u64,
    pub(crate) kernel_end: u64,
    spec: &'static ChipSpec,
    uat: Arc<Uat>,
    pub(crate) status_bo: ARef<AuroraBo>,
    pub(crate) status_mmap_offset: u64,
    status_vmap: kernel::drm::gem::shmem::VMapOwned<gem::AuroraGemData, PAGE_SIZE>,
    owner_file: *mut bindings::drm_file,
    fence_ctx: FenceContexts,
    classic_compute_ptr: AtomicU64,
    classic_render_ptr: AtomicU64,
    #[pin]
    pub(crate) classic_render_pipe: Mutex<Option<VmClassicRenderState>>,
    #[pin]
    inner: Mutex<VmInner>,
}

// SAFETY: `Vm` synchronizes page tables via per-VM `Mutex` and status page via volatile atomics.
unsafe impl Send for Vm {}
// SAFETY: All interior state is synchronized.
unsafe impl Sync for Vm {}

impl Vm {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ddev: &AuroraDrmDevice,
        raw_dev: *mut bindings::device,
        owner_file: *mut bindings::drm_file,
        spec: &'static ChipSpec,
        uat: Arc<Uat>,
        id: u32,
        req_kstart: u64,
        req_kend: u64,
        reset_gen: u64,
    ) -> Result<Arc<Self>> {
        let mask = (PAGE_SIZE as u64) - 1;
        let (kstart, kend) = if req_kstart == 0 && req_kend == 0 {
            if DEFAULT_KERNEL_HOLE_END <= spec.vm_end
                && DEFAULT_KERNEL_HOLE_START >= spec.vm_start
                && (DEFAULT_KERNEL_HOLE_END - DEFAULT_KERNEL_HOLE_START) >= spec.vm_kernel_min_size
            {
                (DEFAULT_KERNEL_HOLE_START, DEFAULT_KERNEL_HOLE_END)
            } else {
                let ks = spec.vm_end.saturating_sub(spec.vm_kernel_min_size) & !mask;
                (ks, spec.vm_end & !mask)
            }
        } else {
            if (req_kstart & mask) != 0
                || (req_kend & mask) != 0
                || req_kend <= req_kstart
                || req_kstart < spec.vm_start
                || req_kend > spec.vm_end
                || (req_kend - req_kstart) < spec.vm_kernel_min_size
            {
                return Err(EINVAL);
            }
            (req_kstart, req_kend)
        };

        let status_bo = gem::create_internal_bo(ddev, PAGE_SIZE, true)?;
        let status_mmap_offset = status_bo.create_mmap_offset()?;
        let status_vmap = status_bo.owned_vmap::<PAGE_SIZE>()?;

        /* Initialize RO VM status page */
        let ptr = status_vmap.addr.cast::<uapi::drm_aurora_vm_status_page>();
        // SAFETY: `status_vmap` is a 16 KiB pinned mapping owned by `Vm`.
        unsafe {
            core::ptr::write_bytes(ptr.cast::<u8>(), 0, PAGE_SIZE);
            core::ptr::write_volatile(&raw mut (*ptr).status, uapi::drm_aurora_vm_status_code_DRM_AURORA_VM_STATUS_OK);
            core::ptr::write_volatile(&raw mut (*ptr).reset_generation, reset_gen);
        }

        let fence_ctx = FenceContexts::new(1, c"aurora-vm", kernel::static_lock_class!())?;
        let pt = PgTable::new(raw_dev, spec.ias_bits, spec.oas_bits)?;
        let uat_for_err = uat.clone();
        let asid = uat.alloc_asid(pt.l1_dma)?;

        let vm = match Arc::pin_init(
            pin_init!(Self {
                id,
                asid,
                kernel_start: kstart,
                kernel_end: kend,
                spec,
                uat,
                status_bo,
                status_mmap_offset,
                status_vmap,
                owner_file,
                fence_ctx,
                classic_compute_ptr: AtomicU64::new(0),
                classic_render_ptr: AtomicU64::new(0),
                classic_render_pipe <- new_mutex!(None),
                inner <- new_mutex!(VmInner {
                    pt,
                    mappings: KVec::new(),
                    classic_compute: None,
                    classic_render: None,
                }),
            }),
            GFP_KERNEL,
        ) {
            Ok(vm) => vm,
            Err(e) => {
                uat_for_err.free_asid(asid);
                return Err(e);
            }
        };
        crate::shim::vma_allow(vm.status_bo.as_raw(), owner_file)?;
        Ok(vm)
    }

    pub(crate) fn new_signaled_fence(&self) -> Result<Fence> {
        let fobj = self.fence_ctx.new_fence(
            0,
            AuroraFenceData {
                qid: self.id,
                is_compute: false,
            },
        )?;
        let fence = Fence::from_fence(&fobj);
        fence.signal();
        Ok(fence)
    }

    #[inline]
    fn validate_va(&self, va: u64, size: u64) -> Result {
        let mask = (PAGE_SIZE as u64) - 1;
        if size == 0 || (va & mask) != 0 || (size & mask) != 0 {
            return Err(EINVAL);
        }
        let end = va.checked_add(size).ok_or(EINVAL)?;
        if va < self.spec.vm_start || end > self.spec.vm_end {
            return Err(EINVAL);
        }
        /* Never allow user binds inside the reserved kernel VA hole or Classic compact aperture */
        if va < self.kernel_end && end > self.kernel_start {
            return Err(EINVAL);
        }
        if self.spec.ias_bits >= 42
            && !self.spec.is_m5_family()
            && va < DEFAULT_KERNEL_HOLE_END
            && end > DEFAULT_KERNEL_HOLE_START
        {
            return Err(EINVAL);
        }
        Ok(())
    }

    #[inline]
    fn validate_bo_prot(bo: &AuroraBo, prot: u32) -> Result {
        if (bo.flags & uapi::drm_aurora_gem_flags_DRM_AURORA_GEM_USERPTR_RO) != 0
            && (prot & uapi::drm_aurora_vm_bind_prot_DRM_AURORA_VM_PROT_WRITE) != 0
        {
            return Err(EACCES);
        }
        Ok(())
    }

    #[inline]
    fn effective_bo_prot(bo: &AuroraBo, prot: u32) -> u32 {
        /* Shared / PRIME / scanout BOs must stay coherent-uncached for display & cross-process consumers */
        if (bo.flags & uapi::drm_aurora_gem_flags_DRM_AURORA_GEM_VM_PRIVATE) == 0 {
            prot & !uapi::drm_aurora_vm_bind_prot_DRM_AURORA_VM_PROT_CACHED
        } else {
            prot
        }
    }

    pub(crate) fn clear_overlapping_mappings(
        mappings: &mut KVec<VmMapping>,
        dropped: &mut KVec<VmMapping>,
        va: u64,
        size: u64,
    ) -> Result<bool> {
        let end = va.saturating_add(size);
        let mut splits: [Option<VmMapping>; 4] = [const { None }; 4];
        let mut n_splits = 0usize;
        let mut had_overlap = false;
        let mut i = 0usize;
        while i < mappings.len() {
            let m_va = mappings[i].va;
            let m_end = m_va.saturating_add(mappings[i].size);
            if m_end <= va || m_va >= end {
                i += 1;
                continue;
            }
            had_overlap = true;
            if m_va >= va && m_end <= end {
                let removed = mappings.swap_remove(i);
                let _ = dropped.push(removed, GFP_KERNEL);
            } else if m_va < va && m_end > end {
                /* Hole punched in middle: keep left in place, append right tail */
                let right_bo = mappings[i]._bo.clone();
                let right_bo_off = mappings[i].bo_offset.saturating_add(end - m_va);
                mappings[i].size = va - m_va;
                if n_splits < splits.len() {
                    splits[n_splits] = Some(VmMapping {
                        va: end,
                        size: m_end - end,
                        bo_offset: right_bo_off,
                        _bo: right_bo,
                    });
                    n_splits += 1;
                }
                i += 1;
            } else if m_va < va {
                mappings[i].size = va - m_va;
                i += 1;
            } else {
                mappings[i].bo_offset = mappings[i].bo_offset.saturating_add(end - m_va);
                mappings[i].va = end;
                mappings[i].size = m_end - end;
                i += 1;
            }
        }
        for s in splits[..n_splits].iter_mut() {
            if let Some(m) = s.take() {
                mappings.push(m, GFP_KERNEL)?;
            }
        }
        Ok(had_overlap)
    }

    /// Unbind all mappings referencing `bo_raw` (called from `DriverObject::close`),
    /// issuing one coalesced TLBI and dropping BO references outside `self.inner.lock()`.
    pub(crate) fn unbind_bo(&self, bo_raw: *const bindings::drm_gem_object) {
        let mut dropped: KVec<VmMapping> = KVec::new();
        let mut min_va = u64::MAX;
        let mut max_end = 0u64;
        {
            let mut g = self.inner.lock();
            let mut i = 0usize;
            while i < g.mappings.len() {
                let matches = g.mappings[i]
                    ._bo
                    .as_ref()
                    .is_some_and(|b| b.as_raw() as *const _ == bo_raw);
                if matches {
                    let m = g.mappings.swap_remove(i);
                    let end = m.va.saturating_add(m.size);
                    g.pt.unmap_range(m.va, m.size);
                    min_va = min_va.min(m.va);
                    max_end = max_end.max(end);
                    let _ = dropped.push(m, GFP_KERNEL);
                } else {
                    i += 1;
                }
            }
        }
        if max_end > min_va {
            self.uat.tlbi_range(self.asid, min_va, max_end - min_va);
        }
        drop(dropped);
    }

    pub(crate) fn bind_bo(
        &self,
        bound_dev: &Device<Bound>,
        bo: &ARef<AuroraBo>,
        va: u64,
        bo_offset: u64,
        size: u64,
        prot: u32,
        single_page: bool,
    ) -> Result {
        self.validate_va(va, size)?;
        Self::validate_bo_prot(bo, prot)?;
        let eff_prot = Self::effective_bo_prot(bo, prot);
        let pages = gem::bo_dma_pages(bo, bound_dev, bo_offset, size, single_page)?;
        let mut dropped: KVec<VmMapping> = KVec::new();
        let needs_tlbi = {
            let mut g = self.inner.lock();
            g.mappings.reserve(4, GFP_KERNEL)?;
            let had_existing = if single_page {
                g.pt.map_user_range(va, pages[0], size, eff_prot, true)?
            } else {
                g.pt.map_user_pages(va, &pages, eff_prot)?
            };
            let ov = Self::clear_overlapping_mappings(&mut g.mappings, &mut dropped, va, size)?;
            g.mappings.push(
                VmMapping {
                    va,
                    size,
                    bo_offset,
                    _bo: Some(bo.clone()),
                },
                GFP_KERNEL,
            )?;
            had_existing || ov
        };
        if needs_tlbi {
            self.uat.tlbi_range(self.asid, va, size);
        } else {
            shim::dsb_sy();
        }
        drop(dropped);
        Ok(())
    }

    /// Execute an entire VM_BIND batch under ONE per-VM lock and ONE coalesced TLBI.
    pub(crate) fn bind_batch(
        &self,
        bound_dev: &Device<Bound>,
        ops: &[(uapi::drm_aurora_vm_bind_op, Option<ARef<AuroraBo>>)],
    ) -> Result {
        /* Phase 1: Validate all ops & resolve DMA pages BEFORE taking VM lock */
        let mut resolved: KVec<(uapi::drm_aurora_vm_bind_op, Option<ARef<AuroraBo>>, KVec<u64>)> =
            KVec::with_capacity(ops.len(), GFP_KERNEL)?;

        for (op, bo_opt) in ops {
            self.validate_va(op.va, op.size)?;
            let pages = match op.op {
                uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_MAP => {
                    let bo = bo_opt.as_ref().ok_or(EINVAL)?;
                    Self::validate_bo_prot(bo, op.prot)?;
                    gem::bo_dma_pages(bo, bound_dev, op.bo_offset, op.size, false)?
                }
                uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_MAP_SINGLE_PAGE => {
                    let bo = bo_opt.as_ref().ok_or(EINVAL)?;
                    Self::validate_bo_prot(bo, op.prot)?;
                    gem::bo_dma_pages(bo, bound_dev, op.bo_offset, op.size, true)?
                }
                uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_UNMAP
                | uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_MAP_ZERO
                | uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_MAP_SCRATCH => KVec::new(),
                _ => return Err(EINVAL),
            };
            resolved.push((*op, bo_opt.clone(), pages), GFP_KERNEL)?;
        }

        /* Phase 2: Commit all PTE mutations under ONE per-VM lock */
        let mut min_va = u64::MAX;
        let mut max_end = 0u64;
        let mut needs_tlbi = false;
        let mut dropped: KVec<VmMapping> = KVec::new();
        let commit_res: Result = (|| {
            let mut g = self.inner.lock();
            g.mappings.reserve(resolved.len().saturating_mul(2) + 4, GFP_KERNEL)?;
            for (op, bo_opt, pages) in resolved.iter() {
                let end = op.va + op.size;

                match op.op {
                    uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_MAP => {
                        let eff_prot = bo_opt
                            .as_ref()
                            .map_or(op.prot, |b| Self::effective_bo_prot(b, op.prot));
                        if g.pt.map_user_pages(op.va, pages, eff_prot)? {
                            needs_tlbi = true;
                        }
                        if Self::clear_overlapping_mappings(&mut g.mappings, &mut dropped, op.va, op.size)? {
                            needs_tlbi = true;
                        }
                        g.mappings.push(
                            VmMapping {
                                va: op.va,
                                size: op.size,
                                bo_offset: op.bo_offset,
                                _bo: bo_opt.clone(),
                            },
                            GFP_KERNEL,
                        )?;
                    }
                    uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_MAP_SINGLE_PAGE => {
                        let eff_prot = bo_opt
                            .as_ref()
                            .map_or(op.prot, |b| Self::effective_bo_prot(b, op.prot));
                        if g.pt.map_user_range(op.va, pages[0], op.size, eff_prot, true)? {
                            needs_tlbi = true;
                        }
                        if Self::clear_overlapping_mappings(&mut g.mappings, &mut dropped, op.va, op.size)? {
                            needs_tlbi = true;
                        }
                        g.mappings.push(
                            VmMapping {
                                va: op.va,
                                size: op.size,
                                bo_offset: op.bo_offset,
                                _bo: bo_opt.clone(),
                            },
                            GFP_KERNEL,
                        )?;
                    }
                    uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_MAP_ZERO => {
                        let ro = (op.prot & !uapi::drm_aurora_vm_bind_prot_DRM_AURORA_VM_PROT_WRITE)
                            | uapi::drm_aurora_vm_bind_prot_DRM_AURORA_VM_PROT_READ;
                        if g.pt.map_user_range(op.va, self.uat.zero_page_dma, op.size, ro, true)? {
                            needs_tlbi = true;
                        }
                        if Self::clear_overlapping_mappings(&mut g.mappings, &mut dropped, op.va, op.size)? {
                            needs_tlbi = true;
                        }
                    }
                    uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_MAP_SCRATCH => {
                        let rw = op.prot
                            | uapi::drm_aurora_vm_bind_prot_DRM_AURORA_VM_PROT_READ
                            | uapi::drm_aurora_vm_bind_prot_DRM_AURORA_VM_PROT_WRITE;
                        if g.pt.map_user_range(op.va, self.uat.scratch_page_dma, op.size, rw, true)? {
                            needs_tlbi = true;
                        }
                        if Self::clear_overlapping_mappings(&mut g.mappings, &mut dropped, op.va, op.size)? {
                            needs_tlbi = true;
                        }
                    }
                    uapi::drm_aurora_vm_bind_op_type_DRM_AURORA_VM_BIND_OP_UNMAP => {
                        g.pt.unmap_range(op.va, op.size);
                        let _ = Self::clear_overlapping_mappings(&mut g.mappings, &mut dropped, op.va, op.size)?;
                        needs_tlbi = true;
                    }
                    _ => {}
                }
                min_va = min_va.min(op.va);
                max_end = max_end.max(end);
            }
            Ok(())
        })();

        /* Phase 3: Coalesced TLBI only when unmapping or replacing existing PTEs;
         * fresh 0 -> valid PTE installation on Apple UAT needs only a DSB SY. */
        if max_end > min_va {
            if needs_tlbi {
                self.uat.tlbi_range(self.asid, min_va, max_end - min_va);
            } else {
                shim::dsb_sy();
            }
        }
        drop(dropped);
        commit_res
    }

    #[inline]
    fn classic_compute_refs(p: &ClassicComputePool) -> ClassicComputePoolRefs {
        while p.counter_lock.swap(true, Ordering::Acquire) {
            core::hint::spin_loop();
        }
        let sub = p.submitted.fetch_add(1, Ordering::Relaxed) + 1;
        // SAFETY: `counter_fw.cpu` is a 16 KiB coherent DMA page, serialized by `counter_lock`.
        unsafe {
            core::ptr::write_volatile(p.counter_fw.cpu.cast::<u64>(), sub.to_le());
        }
        p.counter_fw.clean_range(0, 64);
        shim::dsb_sy();
        p.counter_lock.store(false, Ordering::Release);
        ClassicComputePoolRefs {
            pool_state_gva: p.pool_state_gva,
            page_list_gva: p.page_list_gva,
            preempt_gva: p.preempt_gva,
            aux_gva: p.aux_gva,
            context_store_gva: p.context_store_gva,
            aux_fw: p.aux_fw.gpu_va,
            descriptor_fw: p.descriptor_fw.gpu_va,
            counter_fw: p.counter_fw.gpu_va,
            its_fw: p.its_fw.gpu_va,
            uma_slot: p.uma_slot,
            submitted: sub,
        }
    }

    /// Lazily allocate and map the per-VM 32 MiB Classic 27.2 compute UMA pool
    /// and runtime buffers inside `[kernel_start .. kernel_end)`, then advance
    /// the firmware UMA submission counter by 1.
    pub(crate) fn acquire_classic_compute_pool(
        &self,
        ddev: &AuroraDrmDevice<kernel::drm::Registered>,
        fw: &Arc<Firmware>,
    ) -> Result<ClassicComputePoolRefs> {
        /* Lockless hot path: `ClassicComputePool` is pinned in `KBox` for VM lifetime */
        let cached = self.classic_compute_ptr.load(Ordering::Acquire);
        if cached != 0 {
            // SAFETY: pointer was published with Release after storing KBox in `VmInner`,
            // which stays alive until `Vm::drop` (after all active queues drop).
            let p = unsafe { &*(cached as usize as *const ClassicComputePool) };
            return Ok(Self::classic_compute_refs(p));
        }

        let bound_dev: &Device<Bound> = ddev.as_ref().as_ref();

        /* Slow path (once per VM): allocate backing BOs + FW objects outside VM lock */
        let pool_gva = self.kernel_start + 0x0100_0000;
        let pool_state_gva = self.kernel_start + 0x0300_0000;
        let page_list_gva = self.kernel_start + 0x0302_0000;
        let preempt_gva = self.kernel_start + 0x0303_0000;
        let aux_gva = self.kernel_start + 0x0304_0000;
        let context_store_gva = self.kernel_start + 0x0308_0000;
        if context_store_gva + (COMPUTE_CTX_STORE_BYTES as u64) > self.kernel_end {
            return Err(ENOSPC);
        }

        let pool_bo = gem::create_internal_bo(ddev, COMPUTE_POOL_BYTES, false)?;
        let pool_state_bo = gem::create_internal_bo(ddev, COMPUTE_STATE_BYTES, false)?;
        let page_list_bo = gem::create_internal_bo(ddev, COMPUTE_LIST_BYTES, false)?;
        let preempt_bo = gem::create_internal_bo(ddev, COMPUTE_PREEMPT_BYTES, false)?;
        let context_store_bo = gem::create_internal_bo(ddev, COMPUTE_CTX_STORE_BYTES, false)?;

        /* Seed pool_state (8192 x 4 KiB freelist entries) & page_list (16 x 2 MiB rows) */
        {
            let st_map = pool_state_bo.owned_vmap::<0>()?;
            // SAFETY: `st_map.addr` covers `COMPUTE_STATE_BYTES`.
            let st = unsafe { core::slice::from_raw_parts_mut(st_map.addr.cast::<u8>(), COMPUTE_STATE_BYTES) };
            st.fill(0);
            for i in 0..8192usize {
                put_u64(st, i * 8, pool_gva + (i as u64) * 0x1000);
            }
            shim::clean_range(st.as_mut_ptr(), COMPUTE_STATE_BYTES);
        }
        {
            let pl_map = page_list_bo.owned_vmap::<0>()?;
            // SAFETY: `pl_map.addr` covers `COMPUTE_LIST_BYTES`.
            let pl = unsafe { core::slice::from_raw_parts_mut(pl_map.addr.cast::<u8>(), COMPUTE_LIST_BYTES) };
            pl.fill(0);
            for i in 0..16usize {
                put_u64(pl, i * 64, (1u64 << 61) | (pool_gva + (i as u64) * 0x20_0000));
            }
            shim::clean_range(pl.as_mut_ptr(), COMPUTE_LIST_BYTES);
        }

        let pool_pages = gem::bo_dma_pages(&pool_bo, bound_dev, 0, COMPUTE_POOL_BYTES as u64, false)?;
        let state_pages = gem::bo_dma_pages(&pool_state_bo, bound_dev, 0, COMPUTE_STATE_BYTES as u64, false)?;
        let list_pages = gem::bo_dma_pages(&page_list_bo, bound_dev, 0, COMPUTE_LIST_BYTES as u64, false)?;
        let preempt_pages = gem::bo_dma_pages(&preempt_bo, bound_dev, 0, COMPUTE_PREEMPT_BYTES as u64, false)?;
        let ctx_pages = gem::bo_dma_pages(&context_store_bo, bound_dev, 0, COMPUTE_CTX_STORE_BYTES as u64, false)?;

        let aux_fw = fw.alloc_fw_obj_nosync(COMPUTE_AUX_BYTES, true)?;
        let descriptor_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, false)?;
        let counter_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, false)?;
        let its_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, false)?;
        fw.sync_and_tlbi_fw();

        let uma_slot = fw.alloc_classic_comp_uma_slot()?;
        /* Initialize persistent compute UMA manager descriptor once */
        // SAFETY: `descriptor_fw.cpu` is a 16 KiB coherent DMA page.
        unsafe {
            let d = core::slice::from_raw_parts_mut(descriptor_fw.cpu, 0xa0);
            d.fill(0);
            put_u64(d, 0x00, descriptor_fw.gpu_va);
            put_u32(d, 0x08, uma_slot);
            put_u32(d, 0x10, 2);
            put_u64(d, 0x14, pool_state_gva);
            put_u32(d, 0x1c, 16384);
            put_u32(d, 0x24, 8192);
            put_u32(d, 0x2c, 8192);
            put_u64(d, 0x30, page_list_gva);
            put_u32(d, 0x40, 4);
            put_u32(d, 0x48, 128);
            put_u64(d, 0x4c, counter_fw.gpu_va);
            put_u32(d, 0x5c, 1); /* COMPUTE_EXCLUSION */
            put_u32(d, 0x84, 1);
            put_u32(d, 0x94, 2);
        }
        descriptor_fw.clean_range(0, 0x100);
        aux_fw.clean_all();
        counter_fw.clean_all();
        its_fw.clean_all();

        let new_pool = KBox::new(
            ClassicComputePool {
                fw: fw.clone(),
                _pool_bo: pool_bo,
                _pool_state_bo: pool_state_bo,
                _page_list_bo: page_list_bo,
                _preempt_bo: preempt_bo,
                _context_store_bo: context_store_bo,
                aux_fw,
                descriptor_fw,
                counter_fw,
                its_fw,
                pool_state_gva,
                page_list_gva,
                preempt_gva,
                aux_gva,
                context_store_gva,
                uma_slot,
                submitted: AtomicU64::new(0),
                counter_lock: AtomicBool::new(false),
            },
            GFP_KERNEL,
        )?;

        let mut mapped_new = false;
        let refs = {
            let mut g = self.inner.lock();
            if g.classic_compute.is_none() {
                for (base_va, pages) in [
                    (pool_gva, pool_pages.as_slice()),
                    (pool_state_gva, state_pages.as_slice()),
                    (page_list_gva, list_pages.as_slice()),
                    (preempt_gva, preempt_pages.as_slice()),
                    (context_store_gva, ctx_pages.as_slice()),
                ] {
                    g.pt.map_fw_pages(base_va, pages, PTE_GPU_SHARED_RW)?;
                }
                g.pt.map_fw_pages(aux_gva, &new_pool.aux_fw.pages, PTE_GPU_SHARED_RW)?;
                g.pt.clean_all();
                let ptr = (&*new_pool) as *const ClassicComputePool as usize as u64;
                g.classic_compute = Some(new_pool);
                self.classic_compute_ptr.store(ptr, Ordering::Release);
                mapped_new = true;
            }
            let p = g.classic_compute.as_ref().ok_or(ENOMEM)?;
            Self::classic_compute_refs(p)
        };

        if mapped_new {
            self.uat.tlbi_asid(self.asid);
        } else {
            fw.free_classic_comp_uma_slot(uma_slot);
        }
        Ok(refs)
    }

    /// Lazily lease this VM's single Classic 27.2 Render `(TA, FS)` pipe pair from `Firmware`
    /// so all render queues inside this VM serialize onto one in-order pair.
    /// Returns `(stamp_slot, pair_id)`.
    pub(crate) fn ensure_classic_render_pipe(&self, fw: &Arc<Firmware>) -> Result<(Arc<StampSlot>, u32)> {
        let mut guard = self.classic_render_pipe.lock();
        if let Some(ref st) = *guard {
            return Ok((st.stamp_slot.clone(), st.pipe.pair_id));
        }
        let pipe = fw.checkout_classic_render_pipe()?;
        let pair_id = pipe.pair_id;
        let slot = match Arc::pin_init(
            StampSlot::new_with_base(
                pair_id,
                pipe.stamp_base,
                core::ptr::null_mut(),
                self.status_page_ptr(),
            ),
            GFP_KERNEL,
        ) {
            Ok(s) => s,
            Err(e) => {
                fw.return_classic_render_pipe(pipe);
                return Err(e);
            }
        };
        let fs_stamp_cpu = (pipe.rgraph.cpu as usize) + CL_R_FS_USER_STAMP_OFF;
        fw.register_slot(pipe.fs_event_id, slot.clone(), fs_stamp_cpu);
        *guard = Some(VmClassicRenderState {
            fw: fw.clone(),
            pipe,
            stamp_slot: slot.clone(),
        });
        Ok((slot, pair_id))
    }

    /// Return `(fs_fw_stamp_va, last_target, fs_event_id)` for an optional FS->Compute barrier.
    pub(crate) fn classic_render_barrier_info(&self) -> Option<(u64, u32, u32)> {
        let guard = self.classic_render_pipe.lock();
        guard.as_ref().and_then(|st| {
            if st.pipe.submitted > 0 {
                Some((
                    st.pipe.rgraph.gpu_va + CL_R_FS_FW_STAMP_OFF as u64,
                    st.pipe.last_target,
                    st.pipe.fs_event_id,
                ))
            } else {
                None
            }
        })
    }

    pub(crate) fn detach_classic_render_progress(&self, ptr: *mut uapi::drm_aurora_queue_progress) {
        if ptr.is_null() {
            return;
        }
        let guard = self.classic_render_pipe.lock();
        if let Some(ref st) = *guard {
            st.stamp_slot.detach_progress_ptr(ptr);
        }
    }

    pub(crate) fn abort_classic_render_slot(&self, err: Error) {
        let guard = self.classic_render_pipe.lock();
        if let Some(ref st) = *guard {
            st.stamp_slot.abort_all(err);
        }
    }

    pub(crate) fn latest_classic_render_fence(&self) -> Option<Fence> {
        let guard = self.classic_render_pipe.lock();
        guard.as_ref().and_then(|st| st.stamp_slot.latest_pending())
    }

    /// Advance the per-VM Classic 27.2 Render UMA counter and select the next pass slot.
    /// Caller holds `self.classic_render_pipe` so `uma_submitted`, `init_buffer`, and ring order stay atomic.
    #[inline]
    pub(crate) fn next_classic_render_acquire(&self) -> Result<ClassicRenderAcquire> {
        let cached = self.classic_render_ptr.load(Ordering::Acquire);
        if cached == 0 {
            return Err(ENODEV);
        }
        // SAFETY: pointer was published with Release after storing `KBox<ClassicRenderPool>` in `VmInner`.
        let rp = unsafe { &*(cached as usize as *const ClassicRenderPool) };
        Ok(Self::classic_render_acquire(rp))
    }

    /// Ensure the per-VM Classic 27.2 Render PB heap (64 MiB), 32 MiB render UMA pool,
    /// PB manager, and per-pass slots are allocated & mapped (without advancing counters).
    pub(crate) fn ensure_classic_render_pool_ready(
        &self,
        ddev: &AuroraDrmDevice<kernel::drm::Registered>,
        fw: &Arc<Firmware>,
        pair_id: u32,
    ) -> Result {
        if self.classic_render_ptr.load(Ordering::Acquire) != 0 {
            return Ok(());
        }
        self.init_classic_render_pool(ddev, fw, pair_id)
    }

    #[inline]
    fn classic_render_acquire(rp: &ClassicRenderPool) -> ClassicRenderAcquire {
        let prev = rp.uma_submitted.fetch_add(2, Ordering::Relaxed);
        let sub = prev + 2;
        let cur_rgen = rp.fw.reset_generation();
        let prev_rgen = rp.last_reset_gen.swap(cur_rgen, Ordering::AcqRel);
        // SAFETY: `uma_submitted_fw.cpu` is a 16 KiB coherent DMA page, serialized by `classic_render_pipe`.
        unsafe {
            core::ptr::write_volatile(rp.uma_submitted_fw.cpu.cast::<u64>(), sub.to_le());
        }
        rp.uma_submitted_fw.clean_range(0, 64);
        shim::dsb_sy();

        let sidx = ((prev / 2) as usize) % CLASSIC_RENDER_SLOTS;
        let sl = &rp.slots[sidx];
        ClassicRenderAcquire {
            uma_mgr_fw: rp.uma_desc_fw.gpu_va,
            uma_aux_fw: [rp.uma_aux_fw.gpu_va + 0x100, rp.uma_aux_fw.gpu_va + 0x200],
            uma_gpu: R_AUX_GVA,
            pb_mgr_fw: rp.pb_mgr_fw.gpu_va,
            pb_init_blocks: PB_HEAP_BLOCKS,
            parameter_id: rp.parameter_id,
            uma_submitted: sub,
            init_buffer: prev == 0 || cur_rgen != prev_rgen,
            scene_cpu: sl.scene_fw.cpu,
            scene_fw: sl.scene_fw.gpu_va,
            tpc_gva: sl.tpc_gva,
            tpc_fw: sl.tpc_fw,
            tilemap_gva: sl.tilemap_gva,
            heap_gva: sl.heap_gva,
            scene_user_gva: sl.scene_user_gva,
            scene_list_gva: sl.scene_list_gva,
            scratch_fw: sl.scene_user_fw.gpu_va,
            pre_gva: sl.pre_gva,
            aux_gva: sl.aux_gva,
        }
    }

    fn init_classic_render_pool(
        &self,
        ddev: &AuroraDrmDevice<kernel::drm::Registered>,
        fw: &Arc<Firmware>,
        pair_id: u32,
    ) -> Result {
        if self.classic_render_ptr.load(Ordering::Acquire) != 0 {
            return Ok(());
        }

        let bound_dev: &Device<Bound> = ddev.as_ref().as_ref();

        /* Slow path (once per VM): allocate render PB heap, UMA pool, managers & pass slots.
         * Tie `param_id` and `uma_slot` directly to this VM's mutually-exclusive `pair_id`
         * (`0..8`) so concurrent VMs never collide on firmware UMA or PB slots. */
        let is_g15_abi = self.spec.is_classic_g15();
        let param_id = pair_id & 7;
        let uma_slot = 33 + param_id;

        let pb_heap_bo = gem::create_internal_bo(ddev, PB_HEAP_BYTES, false)?;
        let uma_pool_bo = gem::create_internal_bo(ddev, COMPUTE_POOL_BYTES, false)?;
        let uma_state_bo = gem::create_internal_bo(ddev, COMPUTE_STATE_BYTES, false)?;
        let uma_list_bo = gem::create_internal_bo(ddev, COMPUTE_LIST_BYTES, false)?;

        /* Seed 32 MiB render UMA freelist (8192 x 4 KiB) & 16 x 2 MiB pool rows */
        {
            let st_map = uma_state_bo.owned_vmap::<0>()?;
            // SAFETY: `st_map.addr` covers `COMPUTE_STATE_BYTES`.
            let st = unsafe { core::slice::from_raw_parts_mut(st_map.addr.cast::<u8>(), COMPUTE_STATE_BYTES) };
            st.fill(0);
            for i in 0..8192usize {
                put_u64(st, i * 8, R_POOL_GVA + (i as u64) * 0x1000);
            }
            shim::clean_range(st.as_mut_ptr(), COMPUTE_STATE_BYTES);
        }
        {
            let pl_map = uma_list_bo.owned_vmap::<0>()?;
            // SAFETY: `pl_map.addr` covers `COMPUTE_LIST_BYTES`.
            let pl = unsafe { core::slice::from_raw_parts_mut(pl_map.addr.cast::<u8>(), COMPUTE_LIST_BYTES) };
            pl.fill(0);
            for i in 0..16usize {
                put_u64(pl, i * 64, (1u64 << 61) | (R_POOL_GVA + (i as u64) * 0x20_0000));
            }
            shim::clean_range(pl.as_mut_ptr(), COMPUTE_LIST_BYTES);
        }

        let pb_heap_pages = gem::bo_dma_pages(&pb_heap_bo, bound_dev, 0, PB_HEAP_BYTES as u64, false)?;
        let uma_pool_pages = gem::bo_dma_pages(&uma_pool_bo, bound_dev, 0, COMPUTE_POOL_BYTES as u64, false)?;
        let uma_state_pages = gem::bo_dma_pages(&uma_state_bo, bound_dev, 0, COMPUTE_STATE_BYTES as u64, false)?;
        let uma_list_pages = gem::bo_dma_pages(&uma_list_bo, bound_dev, 0, COMPUTE_LIST_BYTES as u64, false)?;

        let uma_aux_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, true)?;
        let uma_desc_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, false)?;
        let uma_submitted_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, false)?;
        let pb_pages_fw = fw.alloc_fw_obj_nosync(0x8000, true)?;
        let pb_blocks_fw = fw.alloc_fw_obj_nosync(0x8000, false)?;
        let pb_ring_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, false)?;
        let pb_counter_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, false)?;
        let pb_mgr_fw = fw.alloc_fw_obj_nosync(PAGE_SIZE, false)?;

        /* Initialize Render UMA descriptor (COMPUTE_EXCLUSION = 0, slot 33 + param_id) */
        // SAFETY: `uma_desc_fw.cpu` is a 16 KiB coherent DMA page.
        unsafe {
            let d = core::slice::from_raw_parts_mut(uma_desc_fw.cpu, 0xa0);
            d.fill(0);
            put_u64(d, 0x00, uma_desc_fw.gpu_va);
            put_u32(d, 0x08, uma_slot);
            put_u32(d, 0x10, 2);
            put_u64(d, 0x14, R_STATE_GVA);
            put_u32(d, 0x1c, 16384);
            put_u32(d, 0x24, 8192);
            put_u32(d, 0x2c, 8192);
            put_u64(d, 0x30, R_LIST_GVA);
            put_u32(d, 0x40, 4);
            put_u32(d, 0x48, 128);
            put_u64(d, 0x4c, uma_submitted_fw.gpu_va);
            put_u32(d, 0x84, 1);
            put_u32(d, 0x94, 2);
        }

        /* Seed PB page list (2048 x u32), block list (512 x u64), block_ctl, counter & PB manager */
        let pb_compact = PB_HEAP_GVA - 0x10_0000_0000;
        // SAFETY: `pb_pages_fw`, `pb_blocks_fw`, `pb_ring_fw`, `pb_counter_fw`, `pb_mgr_fw` are valid.
        unsafe {
            let pp = core::slice::from_raw_parts_mut(pb_pages_fw.cpu, 0x8000);
            pp.fill(0);
            for i in 0..(PB_HEAP_BLOCKS * 4) {
                let rec = ((pb_compact + (i as u64) * 0x8000) / 0x8000) as u32;
                put_u32(pp, (i as usize) * 4, rec);
            }
            let bb = core::slice::from_raw_parts_mut(pb_blocks_fw.cpu, 0x8000);
            bb.fill(0);
            for b in 0..PB_HEAP_BLOCKS {
                let rec = (pb_compact + (b as u64) * 0x20000) / 0x8000;
                put_u64(bb, (b as usize) * 8, rec);
            }
            let rr = core::slice::from_raw_parts_mut(pb_ring_fw.cpu, 0x40);
            rr.fill(0);
            put_u32(rr, 0, PB_HEAP_BLOCKS);
            put_u32(rr, 4, PB_HEAP_BLOCKS);
            let cc = core::slice::from_raw_parts_mut(pb_counter_fw.cpu, 0x40);
            cc.fill(0);
            put_u64(cc, 0, 1);
            let mm = core::slice::from_raw_parts_mut(pb_mgr_fw.cpu, 0xc0);
            crate::cmd::encode_classic_pb_manager(
                mm,
                is_g15_abi,
                param_id,
                pb_pages_fw.gpu_va,
                R_PB_PAGES_GVA,
                pb_blocks_fw.gpu_va,
                pb_ring_fw.gpu_va,
                pb_counter_fw.gpu_va,
                PB_HEAP_BLOCKS,
            );
        }
        uma_aux_fw.clean_all();
        uma_desc_fw.clean_all();
        uma_submitted_fw.clean_all();
        pb_pages_fw.clean_all();
        pb_blocks_fw.clean_all();
        pb_ring_fw.clean_all();
        pb_counter_fw.clean_all();
        pb_mgr_fw.clean_all();

        /* Allocate 4 per-pass render slots and resolve all DMA page lists before VM lock */
        let mut slots: KVec<ClassicRenderPassSlot> = KVec::with_capacity(CLASSIC_RENDER_SLOTS, GFP_KERNEL)?;
        let mut slot_page_maps: KVec<(u64, KVec<u64>)> = KVec::new();

        for s in 0..CLASSIC_RENDER_SLOTS {
            let base = R_PASS_BASE_GVA + (s as u64) * R_PASS_STRIDE_GVA;
            let pre_gva = [base, base + 0x4000, base + 0x8000];
            let heap_gva = base + 0x10000;
            let scene_user_gva = base + 0x20000;
            let aux_gva = base + 0x30000;
            let scene_list_gva = base + 0x50000;
            let tpc_gva = base + 0x080000;
            let tilemap_gva = base + 0x280000;

            let pre0_bo = gem::create_internal_bo(ddev, 0x4000, false)?;
            let pre1_bo = gem::create_internal_bo(ddev, 0x4000, false)?;
            let pre2_bo = gem::create_internal_bo(ddev, 0x4000, false)?;
            let heap_meta_bo = gem::create_internal_bo(ddev, 0x4000, false)?;
            let aux_bo = gem::create_internal_bo(ddev, 0x20000, false)?;
            let scene_list_bo = gem::create_internal_bo(ddev, 0x4000, false)?;
            let tpc_bo = gem::create_internal_bo(ddev, CLASSIC_TPC_BYTES, false)?;
            let tilemap_bo = gem::create_internal_bo(ddev, CLASSIC_TILEMAP_BYTES, false)?;

            let tpc_pages = gem::bo_dma_pages(&tpc_bo, bound_dev, 0, CLASSIC_TPC_BYTES as u64, false)?;
            let tpc_fw = fw.map_fw_pages(&tpc_pages, true)?;
            let scene_user_fw = fw.alloc_fw_obj_nosync(0x10000, true)?;
            let scene_fw = fw.alloc_fw_obj_nosync(0x4000, true)?;
            scene_user_fw.clean_all();
            scene_fw.clean_all();

            slot_page_maps.push((pre_gva[0], gem::bo_dma_pages(&pre0_bo, bound_dev, 0, 0x4000, false)?), GFP_KERNEL)?;
            slot_page_maps.push((pre_gva[1], gem::bo_dma_pages(&pre1_bo, bound_dev, 0, 0x4000, false)?), GFP_KERNEL)?;
            slot_page_maps.push((pre_gva[2], gem::bo_dma_pages(&pre2_bo, bound_dev, 0, 0x4000, false)?), GFP_KERNEL)?;
            slot_page_maps.push((heap_gva, gem::bo_dma_pages(&heap_meta_bo, bound_dev, 0, 0x4000, false)?), GFP_KERNEL)?;
            slot_page_maps.push((aux_gva, gem::bo_dma_pages(&aux_bo, bound_dev, 0, 0x20000, false)?), GFP_KERNEL)?;
            slot_page_maps.push((scene_list_gva, gem::bo_dma_pages(&scene_list_bo, bound_dev, 0, 0x4000, false)?), GFP_KERNEL)?;
            slot_page_maps.push((tpc_gva, tpc_pages), GFP_KERNEL)?;
            slot_page_maps.push((tilemap_gva, gem::bo_dma_pages(&tilemap_bo, bound_dev, 0, CLASSIC_TILEMAP_BYTES as u64, false)?), GFP_KERNEL)?;

            slots.push(
                ClassicRenderPassSlot {
                    _pre0_bo: pre0_bo,
                    _pre1_bo: pre1_bo,
                    _pre2_bo: pre2_bo,
                    _heap_meta_bo: heap_meta_bo,
                    _aux_bo: aux_bo,
                    _scene_list_bo: scene_list_bo,
                    _tpc_bo: tpc_bo,
                    _tilemap_bo: tilemap_bo,
                    scene_user_fw,
                    scene_fw,
                    tpc_fw,
                    tpc_gva,
                    tilemap_gva,
                    heap_gva,
                    scene_user_gva,
                    scene_list_gva,
                    pre_gva,
                    aux_gva,
                },
                GFP_KERNEL,
            )?;
        }

        fw.sync_and_tlbi_fw();

        let new_rp = KBox::new(
            ClassicRenderPool {
                fw: fw.clone(),
                _pb_heap_bo: pb_heap_bo,
                _uma_pool_bo: uma_pool_bo,
                _uma_state_bo: uma_state_bo,
                _uma_list_bo: uma_list_bo,
                uma_aux_fw,
                uma_desc_fw,
                uma_submitted_fw,
                pb_pages_fw,
                _pb_blocks_fw: pb_blocks_fw,
                _pb_ring_fw: pb_ring_fw,
                _pb_counter_fw: pb_counter_fw,
                pb_mgr_fw,
                parameter_id: param_id,
                uma_submitted: AtomicU64::new(0),
                last_reset_gen: AtomicU64::new(fw.reset_generation()),
                counter_lock: AtomicBool::new(false),
                init_submitted: AtomicBool::new(false),
                slots,
            },
            GFP_KERNEL,
        )?;

        let mut mapped_new = false;
        {
            let mut g = self.inner.lock();
            if g.classic_render.is_none() {
                for (base_va, pages) in [
                    (PB_HEAP_GVA, pb_heap_pages.as_slice()),
                    (R_POOL_GVA, uma_pool_pages.as_slice()),
                    (R_STATE_GVA, uma_state_pages.as_slice()),
                    (R_LIST_GVA, uma_list_pages.as_slice()),
                ] {
                    g.pt.map_fw_pages(base_va, pages, PTE_GPU_SHARED_RW)?;
                }
                g.pt.map_fw_pages(R_AUX_GVA, &new_rp.uma_aux_fw.pages, PTE_GPU_SHARED_RW)?;
                g.pt.map_fw_pages(R_PB_PAGES_GVA, &new_rp.pb_pages_fw.pages, PTE_GPU_SHARED_RW)?;
                for (base_va, pages) in slot_page_maps.iter() {
                    g.pt.map_fw_pages(*base_va, pages.as_slice(), PTE_GPU_SHARED_RW)?;
                }
                for sl in new_rp.slots.iter() {
                    g.pt.map_fw_pages(sl.scene_user_gva, &sl.scene_user_fw.pages, PTE_GPU_SHARED_RW)?;
                }
                g.pt.clean_all();
                let ptr = (&*new_rp) as *const ClassicRenderPool as usize as u64;
                g.classic_render = Some(new_rp);
                self.classic_render_ptr.store(ptr, Ordering::Release);
                mapped_new = true;
            }
        }

        if mapped_new {
            self.uat.tlbi_asid(self.asid);
        }
        Ok(())
    }

    /// Map a contiguous DMA allocation into this VM's private kernel aperture `[0x70_0000_0000..0x71_0000_0000)`.
    pub(crate) fn map_internal_contig(&self, gva: u64, dma: u64, size: u64) -> Result {
        {
            let mut g = self.inner.lock();
            g.pt.map_fw_range(gva, dma, size, PTE_GPU_SHARED_RW)?;
            g.pt.clean_all();
        }
        self.uat.tlbi_asid(self.asid);
        Ok(())
    }

    /// Map non-contiguous DMA pages into this VM's private kernel aperture.
    pub(crate) fn map_internal_pages(&self, gva: u64, pages: &[u64]) -> Result {
        {
            let mut g = self.inner.lock();
            for (i, &pa) in pages.iter().enumerate() {
                g.pt.map_fw_range(
                    gva + (i as u64) * (PAGE_SIZE as u64),
                    pa,
                    PAGE_SIZE as u64,
                    PTE_GPU_SHARED_RW,
                )?;
            }
            g.pt.clean_all();
        }
        self.uat.tlbi_asid(self.asid);
        Ok(())
    }

    #[inline]
    pub(crate) fn status_page_ptr(&self) -> *mut uapi::drm_aurora_vm_status_page {
        self.status_vmap.addr.cast::<uapi::drm_aurora_vm_status_page>()
    }

    #[inline]
    pub(crate) fn is_faulted(&self) -> bool {
        let ptr = self.status_page_ptr();
        // SAFETY: `status_vmap` is valid for the lifetime of `Vm`.
        let st = unsafe { core::ptr::read_volatile(&raw const (*ptr).status) };
        st != uapi::drm_aurora_vm_status_code_DRM_AURORA_VM_STATUS_OK
    }

    /// Resolve a user GPU VA covering an 8-byte timestamp cell to `(bo, byte_offset)`.
    pub(crate) fn lookup_bo_at_va(&self, va: u64) -> Option<(ARef<AuroraBo>, usize)> {
        let end = va.checked_add(8)?;
        let g = self.inner.lock();
        for m in g.mappings.iter() {
            let m_end = m.va.saturating_add(m.size);
            if va >= m.va && end <= m_end {
                let bo = m._bo.as_ref()?;
                if bo.userptr.is_some() {
                    return None;
                }
                let bo_off = m.bo_offset.checked_add(va - m.va)?;
                let off_usize = usize::try_from(bo_off).ok()?;
                if off_usize.checked_add(8)? <= bo.size() {
                    return Some((bo.clone(), off_usize));
                }
                return None;
            }
        }
        None
    }

    pub(crate) fn note_fault(&self, status: u32, fault_va: u64, unit: u32, flags: u32, reset_gen: u64) {
        let ptr = self.status_vmap.addr.cast::<uapi::drm_aurora_vm_status_page>();
        // SAFETY: `status_vmap` is valid for the lifetime of `Vm`.
        unsafe {
            let prev = core::ptr::read_volatile(&raw const (*ptr).fault_count);
            core::ptr::write_volatile(&raw mut (*ptr).fault_count, prev.wrapping_add(1));
            core::ptr::write_volatile(&raw mut (*ptr).last_fault_va, fault_va);
            core::ptr::write_volatile(&raw mut (*ptr).last_fault_unit, unit);
            core::ptr::write_volatile(&raw mut (*ptr).last_fault_flags, flags);
            core::ptr::write_volatile(&raw mut (*ptr).reset_generation, reset_gen);
            core::sync::atomic::fence(Ordering::Release);
            core::ptr::write_volatile(&raw mut (*ptr).status, status);
        }
    }
}

#[pinned_drop]
impl PinnedDrop for Vm {
    fn drop(self: Pin<&mut Self>) {
        if let Some(mut st) = self.classic_render_pipe.lock().take() {
            // SAFETY: offsets lie within `rgraph` (`CL_R_GRAPH_BYTES` = 0x9000).
            unsafe {
                st.fw.drain_classic_qstate(
                    st.pipe.rgraph.cpu.add(CL_R_TA_QSTATE_OFF),
                    st.pipe.rgraph.cpu.add(CL_R_TA_USER_STAMP_OFF),
                    st.pipe.last_target,
                );
                st.fw.drain_classic_qstate(
                    st.pipe.rgraph.cpu.add(CL_R_FS_QSTATE_OFF),
                    st.pipe.rgraph.cpu.add(CL_R_FS_USER_STAMP_OFF),
                    st.pipe.last_target,
                );
            }
            st.fw.unregister_slot(st.pipe.fs_event_id);
            st.stamp_slot.detach_pages();
            st.pipe.stamp_base = st.stamp_slot.current_stamp();
            st.fw.return_classic_render_pipe(st.pipe);
        }
        /* Retain Classic 27.2 UMA/PB firmware descriptors per slot so firmware never
         * dereferences an unmapped `uma_mgr`/`pb_mgr` pointer after VM teardown. */
        let (retired_render, retired_compute) = {
            let mut g = self.inner.lock();
            (g.classic_render.take(), g.classic_compute.take())
        };
        if let Some(rp) = retired_render {
            let rp = KBox::into_inner(rp);
            let slot = 33 + rp.parameter_id;
            let mut objs = KVec::new();
            let _ = objs.push(rp.uma_aux_fw, GFP_KERNEL);
            let _ = objs.push(rp.uma_desc_fw, GFP_KERNEL);
            let _ = objs.push(rp.uma_submitted_fw, GFP_KERNEL);
            let _ = objs.push(rp.pb_pages_fw, GFP_KERNEL);
            let _ = objs.push(rp._pb_blocks_fw, GFP_KERNEL);
            let _ = objs.push(rp._pb_ring_fw, GFP_KERNEL);
            let _ = objs.push(rp._pb_counter_fw, GFP_KERNEL);
            let _ = objs.push(rp.pb_mgr_fw, GFP_KERNEL);
            rp.fw.retire_classic_slot(slot, objs);
        }
        if let Some(cp) = retired_compute {
            let cp = KBox::into_inner(cp);
            let slot = cp.uma_slot;
            let mut objs = KVec::new();
            let _ = objs.push(cp.aux_fw, GFP_KERNEL);
            let _ = objs.push(cp.descriptor_fw, GFP_KERNEL);
            let _ = objs.push(cp.counter_fw, GFP_KERNEL);
            let _ = objs.push(cp.its_fw, GFP_KERNEL);
            cp.fw.retire_classic_slot(slot, objs);
            cp.fw.free_classic_comp_uma_slot(slot);
        }
        crate::shim::vma_revoke(self.status_bo.as_raw(), self.owner_file);
        self.uat.free_asid(self.asid);
    }
}
