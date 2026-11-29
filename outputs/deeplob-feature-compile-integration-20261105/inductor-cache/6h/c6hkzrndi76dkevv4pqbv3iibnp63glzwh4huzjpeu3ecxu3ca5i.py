
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_mul_pow_rsub_slice_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 986952}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_pow_rsub_slice_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 41984
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 82) % 256)
    x0 = (xindex % 82)
    x2 = xindex // 20992
    x3 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 32, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x1).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x1).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 16, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0 + 82*(x1) + 20992*x2), tmp14 & xmask, other=0.0)
    tmp16 = tmp7 >= tmp12
    tmp17 = tl.full([1], 256, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr0 + (1312 + x0 + 82*((-16) + (x1)) + 20992*x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr1 + (x0), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.full([1], 1.0, tl.float32)
    tmp23 = tmp22 - tmp21
    tmp24 = tmp23 * tmp23
    tmp25 = tmp24 * tmp24
    tmp26 = tmp25 * tmp25
    tmp27 = tmp26 * tmp26
    tmp28 = tl.load(in_ptr0 + (x0 + 82*((-16) + (x1)) + 20992*x2), tmp19 & xmask, other=0.0)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp20 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp19, tmp30, tmp31)
    tmp33 = tl.where(tmp13, tmp15, tmp32)
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp6, tmp33, tmp34)
    tmp36 = tmp0 >= tmp5
    tmp37 = tl.full([1], 256, tl.int64)
    tmp38 = tmp0 < tmp37
    tmp39 = tl.load(in_ptr2 + (x0 + 82*((-32) + x1) + 18368*x2), tmp36 & xmask, other=0.0)
    tmp40 = tl.where(tmp6, tmp35, tmp39)
    tl.store(out_ptr0 + (x3), tmp40, xmask)
