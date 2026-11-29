
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_cat_flip_index_index_select_mul_new_ones_select_slice_sub_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 49344}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_cat_flip_index_index_select_mul_new_ones_select_slice_sub_unsqueeze_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 12)
    x1 = ((xindex // 12) % 256)
    x2 = xindex // 3072
    x4 = xindex // 12
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = (tl.full([XBLOCK], 52, tl.int32)).to(tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert(((0 <= tmp4) & (tmp4 < 52)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 52")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 52*x1 + 14144*x2), xmask, eviction_policy='evict_last')
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 + tmp8
    tmp10 = (16 + x1).to(tl.int32)
    tmp11 = tmp10 - tmp9
    tmp12 = (tl.full([XBLOCK], 272, tl.int32)).to(tl.int32)
    tmp13 = tmp11 + tmp12
    tmp14 = tmp11 < 0
    tmp15 = tl.where(tmp14, tmp13, tmp11)
    tl.device_assert(((0 <= tmp15) & (tmp15 < 272)) | ~(xmask), "index out of bounds: 0 <= tmp15 < 272")
    tmp17 = tl.load(in_ptr3 + (tmp4 + 52*tmp15 + 14144*x2), xmask, eviction_policy='evict_last')
    tmp18 = tmp6 - tmp17
    tmp19 = (16 + x1).to(tl.int64)
    tmp20 = (tmp19).to(tl.int64)
    tmp21 = tmp20 - tmp9
    tmp22 = tmp21 + tmp12
    tmp23 = tmp21 < 0
    tmp24 = tl.where(tmp23, tmp22, tmp21)
    tl.device_assert(((0 <= tmp24) & (tmp24 < 272)) | ~(xmask), "index out of bounds: 0 <= tmp24 < 272")
    tmp26 = (tmp24).to(tl.int32)
    tmp27 = tl.full([1], 0, tl.int64)
    tmp28 = tmp26 >= tmp27
    tmp29 = (tmp24).to(tl.int64)
    tmp30 = (tmp29).to(tl.int64)
    tmp31 = tl.full([1], 16, tl.int64)
    tmp32 = tmp30 < tmp31
    tmp33 = tl.load(in_ptr4 + (929 + (-1)*(tmp24) + 930*x2), tmp32 & xmask, eviction_policy='evict_last', other=0.0)
    tmp34 = tmp26 >= tmp31
    tmp35 = tl.full([1], 272, tl.int64)
    tmp36 = tmp26 < tmp35
    tmp37 = tl.full([1], 1.0, tl.float32)
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp34, tmp37, tmp38)
    tmp40 = tl.where(tmp32, tmp33, tmp39)
    tmp41 = tmp18 * tmp40
    tl.store(out_ptr0 + (x0 + 94*x4), tmp41, xmask)
