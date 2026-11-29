
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_cat_mul_pow_rsub_select_slice_unsqueeze_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 924632}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_cat_mul_pow_rsub_select_slice_unsqueeze_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 41984
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 82) % 256)
    x0 = (xindex % 82)
    x2 = xindex // 20992
    x3 = xindex
    x4 = xindex // 82
    tmp39 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr3 + (832 + x0 + 930*x2), xmask, eviction_policy='evict_last')
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 128, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x1).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x1).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 64, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0 + 82*(x1) + 20992*x2), tmp14 & xmask, other=0.0)
    tmp16 = tmp7 >= tmp12
    tmp17 = tl.full([1], 256, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr0 + (5248 + x0 + 82*((-64) + (x1)) + 20992*x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr1 + (x0), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.full([1], 1.0, tl.float32)
    tmp23 = tmp22 - tmp21
    tmp24 = tl.full([1], 64.0, tl.float32)
    tmp25 = libdevice.pow(tmp23, tmp24)
    tmp26 = tl.load(in_ptr0 + (x0 + 82*((-64) + (x1)) + 20992*x2), tmp19 & xmask, other=0.0)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp20 + tmp27
    tmp29 = tl.full(tmp28.shape, 0.0, tmp28.dtype)
    tmp30 = tl.where(tmp19, tmp28, tmp29)
    tmp31 = tl.where(tmp13, tmp15, tmp30)
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tmp0 >= tmp5
    tmp35 = tl.full([1], 256, tl.int64)
    tmp36 = tmp0 < tmp35
    tmp37 = tl.load(in_ptr2 + (x0 + 82*((-128) + x1) + 10496*x2), tmp34 & xmask, other=0.0)
    tmp38 = tl.where(tmp6, tmp33, tmp37)
    tmp40 = tl.full([1], 1.0, tl.float32)
    tmp41 = tmp40 - tmp39
    tmp42 = (1 + x1).to(tl.float32)
    tmp43 = (tmp42).to(tl.float32)
    tmp44 = libdevice.pow(tmp41, tmp43)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp38 + tmp46
    tl.store(out_ptr1 + (x0 + 94*x4), tmp47, xmask)
