// SPDX-License-Identifier: GPL-2.0-only

//! Aurora DRM driver registration, platform probe/unbind, and 26-compatible
//! Device Tree match table (M1 through M6 + A18 Pro).

#![allow(dead_code)]

use core::sync::atomic::{AtomicI64, AtomicU32};
use kernel::bindings;
use kernel::device::{Core, DeviceContext};
use kernel::dma::{Device as DmaDevice, DmaMask};
use kernel::drm::{self, ioctl};
use kernel::macros::vtable;
use kernel::of;
use kernel::platform;
use kernel::prelude::*;
use kernel::sync::aref::ARef;
use kernel::sync::Arc;

use crate::chip::{self, ChipSpec, OppTable, Topology};
use crate::file::AuroraFile;
use crate::fw::Firmware;
use crate::gem::AuroraGemData;
use crate::shim::{ClpcGuard, IoRegion, PmGuard};
use crate::uat::Uat;

pub(crate) struct AuroraDrmDriver;
pub(crate) type AuroraDrmDevice<Ctx = drm::Normal> = drm::Device<AuroraDrmDriver, Ctx>;

const INFO: drm::driver::DriverInfo = drm::driver::DriverInfo {
    major: 2,
    minor: 0,
    patchlevel: 0,
    name: c"aurora",
    desc: c"Aurora GPU driver for Apple Silicon AGX",
};

#[pin_data]
pub(crate) struct AuroraRegData<'a> {
    pub(crate) raw_dev: *mut bindings::device,
    pub(crate) spec: &'static ChipSpec,
    pub(crate) topo: Topology,
    pub(crate) uat: Arc<Uat>,
    pub(crate) fw: Arc<Firmware>,
    pub(crate) mem_bytes: AtomicI64,
    pub(crate) next_vm_id: AtomicU32,
    pub(crate) next_queue_id: AtomicU32,
    _marker: core::marker::PhantomData<&'a ()>,
}

// SAFETY: `raw_dev` is bound for the lifetime of `AuroraRegData<'a>`; all other fields are Send+Sync.
unsafe impl Send for AuroraRegData<'_> {}
// SAFETY: all shared fields are immutable, atomic, or internally synchronized.
unsafe impl Sync for AuroraRegData<'_> {}

#[vtable]
impl drm::driver::Driver for AuroraDrmDriver {
    type Data = ();
    type RegistrationData<'a> = AuroraRegData<'a>;
    type File = AuroraFile;
    type Object = drm::gem::shmem::Object<AuroraGemData>;
    type ParentDevice<Ctx: DeviceContext> = platform::Device<Ctx>;

    const INFO: drm::driver::DriverInfo = INFO;
    const FEAT_RENDER: bool = true;
    const FEAT_SYNCOBJ: bool = true;
    const FEAT_SYNCOBJ_TIMELINE: bool = true;

    kernel::declare_drm_ioctls! {
        (AURORA_GET_INFO,        drm_aurora_device_info,
            ioctl::RENDER_ALLOW, crate::file::AuroraFile::get_info),
        (AURORA_GET_TIME,        drm_aurora_get_time,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::get_time),
        (AURORA_VM_CREATE,       drm_aurora_vm_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::vm_create),
        (AURORA_VM_DESTROY,      drm_aurora_vm_destroy,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::vm_destroy),
        (AURORA_VM_BIND,         drm_aurora_vm_bind,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::vm_bind),
        (AURORA_GEM_CREATE,      drm_aurora_gem_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::gem_create),
        (AURORA_GEM_USERPTR,     drm_aurora_gem_userptr,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::gem_userptr),
        (AURORA_GEM_MMAP_OFFSET, drm_aurora_gem_mmap_offset,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::gem_mmap_offset),
        (AURORA_GEM_CONTROL,     drm_aurora_gem_control,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::gem_control),
        (AURORA_QUEUE_CREATE,    drm_aurora_queue_create,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::queue_create),
        (AURORA_QUEUE_DESTROY,   drm_aurora_queue_destroy,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::queue_destroy),
        (AURORA_KICK,            drm_aurora_kick,
            ioctl::AUTH | ioctl::RENDER_ALLOW, crate::file::AuroraFile::kick),
    }
}

pub(crate) struct AuroraPlatformDriver;

pub(crate) struct AuroraPlatformData<'bound> {
    _drm_dev: ARef<AuroraDrmDevice>,
    _reg: drm::Registration<'bound, AuroraDrmDriver>,
    fw: Arc<Firmware>,
    _uat: Arc<Uat>,
    _sgx: IoRegion,
    _asc: IoRegion,
    _clpc: ClpcGuard,
    _pm: PmGuard,
}

// SAFETY: driver lifetime resources are torn down strictly in `Drop` order on unbind.
unsafe impl Send for AuroraPlatformData<'_> {}
// SAFETY: platform device data is only dropped on unbind.
unsafe impl Sync for AuroraPlatformData<'_> {}

impl Drop for AuroraPlatformData<'_> {
    fn drop(&mut self) {
        self.fw.set_clpc_ctx(core::ptr::null_mut());
        self.fw.shutdown();
    }
}

kernel::of_device_table!(
    OF_TABLE,
    <AuroraPlatformDriver as platform::Driver>::IdInfo,
    [
        (of::DeviceId::new(c"apple,agx-t8103"), 0x8103u32),
        (of::DeviceId::new(c"apple,agx-t6000"), 0x6000u32),
        (of::DeviceId::new(c"apple,agx-t6001"), 0x6001u32),
        (of::DeviceId::new(c"apple,agx-t6002"), 0x6002u32),
        (of::DeviceId::new(c"apple,agx-t8112"), 0x8112u32),
        (of::DeviceId::new(c"apple,agx-t6020"), 0x6020u32),
        (of::DeviceId::new(c"apple,agx-t6021"), 0x6021u32),
        (of::DeviceId::new(c"apple,agx-t6022"), 0x6022u32),
        (of::DeviceId::new(c"apple,agx-t8122"), 0x8122u32),
        (of::DeviceId::new(c"apple,agx-t6030"), 0x6030u32),
        (of::DeviceId::new(c"apple,agx-t6031"), 0x6031u32),
        (of::DeviceId::new(c"apple,agx-t6032"), 0x6031u32),
        (of::DeviceId::new(c"apple,agx-t8132"), 0x8132u32),
        (of::DeviceId::new(c"apple,agx-t6040"), 0x6040u32),
        (of::DeviceId::new(c"apple,agx-t6041"), 0x6041u32),
        (of::DeviceId::new(c"apple,agx-t8140"), 0x8140u32),
        (of::DeviceId::new(c"apple,agx-t8142"), 0x8142u32),
        (of::DeviceId::new(c"gpu,t6050"),       0x6050u32),
        (of::DeviceId::new(c"apple,agx-t6050"), 0x6050u32),
        (of::DeviceId::new(c"apple,agx-g17s"),  0x6050u32),
        (of::DeviceId::new(c"apple,agx-t6051"), 0x6051u32),
        (of::DeviceId::new(c"apple,agx-g17c"),  0x6051u32),
        (of::DeviceId::new(c"apple,agx-t6052"), 0x6052u32),
        (of::DeviceId::new(c"apple,agx-g17d"),  0x6052u32),
        (of::DeviceId::new(c"apple,agx-t8152"), 0x8152u32),
        (of::DeviceId::new(c"apple,agx-g18g"),  0x8152u32),
    ]
);

impl platform::Driver for AuroraPlatformDriver {
    type IdInfo = u32;
    type Data<'bound> = AuroraPlatformData<'bound>;

    const OF_ID_TABLE: Option<of::IdTable<Self::IdInfo>> = Some(&OF_TABLE);

    fn probe<'bound>(
        pdev: &'bound platform::Device<Core<'_>>,
        id_info: Option<&'bound Self::IdInfo>,
    ) -> impl PinInit<Self::Data<'bound>, Error> + 'bound {
        let res: Result<Self::Data<'bound>> = (|| {
            let chip_id = *id_info.ok_or(ENODEV)?;
            let mut spec = chip::lookup_by_id(chip_id).ok_or(ENODEV)?;
            let dev = pdev.as_ref();
            let raw_dev = dev.as_raw();
            // SAFETY: `pdev` embeds `struct device` at `bindings::platform_device::dev`.
            let raw_pdev = unsafe {
                kernel::container_of!(raw_dev, bindings::platform_device, dev)
            };

            /* Acquire optional CLPC GPU demand handle before powering GPU (honors -EPROBE_DEFER) */
            let clpc = ClpcGuard::get(raw_dev)?;

            /* Stage 1: Power domains & runtime PM */
            dev_info!(dev, "Aurora GPU probe [1/5]: powering domains ({})\n", spec.name);
            let pm = PmGuard::attach(
                raw_dev,
                spec.is_classic(),
                spec.has_flag(crate::chip::CHIP_F_PMP_GPU_PREP),
            )?;

            let mask = DmaMask::new::<42>();
            // SAFETY: DMA mask setup during probe before any DMA allocations.
            unsafe { pdev.dma_set_mask_and_coherent(mask) }?;

            /* Stage 2: Map MMIO (honoring IORESOURCE_MEM_NONPOSTED + asc 0x4000 clamp) */
            let asc = IoRegion::ioremap(raw_pdev, 0, Some(c"asc")).ok_or(ENODEV)?;
            let sgx = IoRegion::ioremap(raw_pdev, 1, Some(c"sgx")).ok_or(ENODEV)?;

            let mem_pct = crate::module_parameters::mem_limit_pct.value();
            let sf_param = crate::module_parameters::soft_faults.value();
            let soft_faults = sf_param == 1 || (sf_param == 2 && spec.gpu_gen >= 16);
            let topo = Topology::discover(&mut spec, sgx.base, sgx.size, mem_pct, soft_faults);
            let mut min_sram_uv = [0u32; 1];
            let sram_floor_mv = if crate::shim::of_read_u32_array(
                raw_dev,
                c"apple,min-sram-microvolt",
                &mut min_sram_uv,
            ) == 0 && min_sram_uv[0] >= 100_000
            {
                min_sram_uv[0] / 1000
            } else {
                720
            };
            let opp = OppTable::load(raw_dev, spec.is_classic(), sram_floor_mv);

            /* Stage 3: UAT initialization */
            let uat = Uat::new(raw_dev, spec)?;
            dev_info!(
                dev,
                "Aurora GPU probe [2/5]: {} id={:#010x} counts={:#010x} clusters={} cores={} opps={}(aux={},l={}) clpc={} dt_uat={}/{}/{}/{}\n",
                spec.name,
                topo.id_version_raw,
                topo.id_counts_raw,
                topo.num_clusters_total,
                topo.num_cores_total,
                opp.count,
                opp.aux_count,
                opp.lanes,
                u32::from(clpc.is_present()),
                uat.dt_uat[0],
                uat.dt_uat[1],
                uat.dt_uat[2],
                uat.dt_uat[3],
            );
            dev_info!(dev, "Aurora GPU probe [3/5]: UAT initialized\n");

            /* Stage 4: RTKit firmware boot */
            dev_info!(dev, "Aurora GPU probe [4/5]: starting RTKit firmware\n");
            let fw = Firmware::boot(raw_dev, raw_pdev, spec, &topo, &opp, uat.clone(), &asc, &sgx)?;
            fw.set_clpc_ctx(clpc.raw());
            pm.post_fw_ready();

            /* Stage 5: Register DRM device */
            let drm_unreg = drm::UnregisteredDevice::<AuroraDrmDriver>::new(pdev, Ok(()))?;
            let drm_aref: ARef<AuroraDrmDevice> = (&*drm_unreg).into();
            let uat_reg = uat.clone();
            let fw_reg = fw.clone();
            let reg_init = pin_init!(AuroraRegData {
                raw_dev,
                spec,
                topo,
                uat: uat_reg,
                fw: fw_reg,
                mem_bytes: AtomicI64::new(0),
                next_vm_id: AtomicU32::new(1),
                next_queue_id: AtomicU32::new(1),
                _marker: core::marker::PhantomData,
            });
            // SAFETY: `reg` is stored in `AuroraPlatformData<'bound>` and dropped on unbind.
            let reg = unsafe { drm::Registration::new(dev, drm_unreg, reg_init, 0) }?;

            dev_info!(
                dev,
                "Aurora GPU probe [5/5]: {} ready (tier={}, hal={}, asids={}..={})\n",
                spec.name,
                spec.sched_tier,
                spec.hal_gen,
                spec.first_user_asid,
                spec.last_user_asid,
            );

            Ok(AuroraPlatformData {
                _drm_dev: drm_aref,
                _reg: reg,
                fw,
                _uat: uat,
                _sgx: sgx,
                _asc: asc,
                _clpc: clpc,
                _pm: pm,
            })
        })();
        res
    }
}
