
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_mul_pow_rsub_slice_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 15618376}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_pow_rsub_slice_6(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 650752
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 82) % 248)
    x0 = (xindex % 82)
    x2 = xindex // 20336
    x3 = (xindex % 20336)
    tmp23 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp0 = (8 + x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (8 + x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 4, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 82*(8 + x1) + 20992*x2), tmp6 & xmask, other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 256, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (328 + x0 + 82*(4 + x1) + 20992*x2), tmp8 & xmask, other=0.0)
    tmp12 = tl.load(in_ptr1 + (x0), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.full([1], 1.0, tl.float32)
    tmp14 = tmp13 - tmp12
    tmp15 = tmp14 * tmp14
    tmp16 = tmp15 * tmp15
    tmp17 = tl.load(in_ptr0 + (x0 + 82*(4 + x1) + 20992*x2), tmp8 & xmask, other=0.0)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp11 + tmp18
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp8, tmp19, tmp20)
    tmp22 = tl.where(tmp6, tmp7, tmp21)
    tmp24 = tl.full([1], 1.0, tl.float32)
    tmp25 = tmp24 - tmp23
    tmp26 = tmp25 * tmp25
    tmp27 = tmp26 * tmp26
    tmp28 = tmp27 * tmp27
    tmp29 = (x1).to(tl.int32)
    tmp30 = tmp29 >= tmp1
    tmp31 = (x1).to(tl.int64)
    tmp32 = (tmp31).to(tl.int64)
    tmp33 = tmp32 < tmp5
    tmp34 = tl.load(in_ptr0 + (x0 + 82*(x1) + 20992*x2), tmp33 & xmask, other=0.0)
    tmp35 = tmp29 >= tmp5
    tmp36 = tmp29 < tmp9
    tmp37 = tl.load(in_ptr0 + (328 + x0 + 82*((-4) + x1) + 20992*x2), tmp35 & xmask, other=0.0)
    tmp38 = tl.load(in_ptr1 + (x0), tmp35 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = tl.full([1], 1.0, tl.float32)
    tmp40 = tmp39 - tmp38
    tmp41 = tmp40 * tmp40
    tmp42 = tmp41 * tmp41
    tmp43 = tl.load(in_ptr0 + (x0 + 82*((-4) + x1) + 20992*x2), tmp35 & xmask, other=0.0)
    tmp44 = tmp42 * tmp43
    tmp45 = tmp37 + tmp44
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp35, tmp45, tmp46)
    tmp48 = tl.where(tmp33, tmp34, tmp47)
    tmp49 = tmp28 * tmp48
    tmp50 = tmp22 + tmp49
    tl.store(out_ptr0 + (x3 + 20352*x2), tmp50, xmask)
