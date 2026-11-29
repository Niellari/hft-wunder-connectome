# AOT ID: ['0_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/2w/c2wv43rn2mw73goxhy2rc4vws3rl7j5qfyisiz2qeeuu36dzl52y.py
# Topologically Sorted Source Nodes: [getitem, history, flip], Original ATen: [aten.select, aten.slice, aten.view, aten.flip]
# Source node to ATen node mapping:
#   flip => rev
#   getitem => select, select_1, slice_1
#   history => view
# Graph fragment:
#   %arg1_1 : Tensor "f32[32, 1, 1, 930][930, 930, 930, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %select : Tensor "f32[32, 1, 930][930, 930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 0), kwargs = {})
#   %select_1 : Tensor "f32[32, 930][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select, 1, 0), kwargs = {})
#   %slice_1 : Tensor "f32[32, 832][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%select_1, 1, 0, 832), kwargs = {})
#   %view : Tensor "f32[32, 16, 52][930, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_1, [32, 16, 52]), kwargs = {})
#   %rev : Tensor "f32[32, 16, 52][832, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%view, [1]), kwargs = {})
#   return %rev
triton_poi_fused_flip_select_slice_view_0 = async_compile.triton('triton_poi_fused_flip_select_slice_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_flip_select_slice_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 319488}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_flip_select_slice_view_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 26624
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 52)
    x1 = ((xindex // 52) % 16)
    x2 = xindex // 832
    x3 = (xindex % 832)
    tmp0 = tl.load(in_ptr0 + (780 + x0 + ((-52)*x1) + 930*x2), xmask)
    tl.store(out_ptr0 + (x3 + 14144*x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/r4/cr4wjk3by75h4bssvkl6ujkqq62tg2k37zn7ayhp5th6l3t2cidq.py
# Topologically Sorted Source Nodes: [values], Original ATen: [aten.index_select]
# Source node to ATen node mapping:
#   values => index
# Graph fragment:
#   %arg2_1 : Tensor "i64[52][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg0_1 : Tensor "f32[32, 256, 112][28672, 112, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %index : Tensor "f32[32, 256, 52][13312, 52, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg0_1, [None, None, %arg2_1]), kwargs = {})
#   return %index
triton_poi_fused_index_select_1 = async_compile.triton('triton_poi_fused_index_select_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_index_select_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 3408288}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_index_select_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 425984
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 52)
    x3 = xindex // 52
    x2 = xindex // 13312
    x4 = (xindex % 13312)
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = (tl.full([XBLOCK], 112, tl.int32)).to(tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert((0 <= tmp4) & (tmp4 < 112), "index out of bounds: 0 <= tmp4 < 112")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 112*x3), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x4 + 14144*x2), tmp6, None)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/v3/cv3mr44ayyr4hg4gu33jugan7eisvnb6atu3jfud6z44auselh2k.py
# Topologically Sorted Source Nodes: [valid, flip_1, new_ones, flags, index_select_1, arange, positions, getitem_5, getitem_6, add_1, lag_positions, getitem_7, getitem_8, sub_2, getitem_9, difference], Original ATen: [aten.select, aten.slice, aten.flip, aten.new_ones, aten.cat, aten.index_select, aten.arange, aten.add, aten.unsqueeze, aten.sub, aten.index, aten.mul]
# Source node to ATen node mapping:
#   add_1 => add_1
#   arange => iota
#   difference => mul_1
#   flags => cat_1
#   flip_1 => rev_1
#   getitem_5 => unsqueeze_1
#   getitem_6 => unsqueeze_2
#   getitem_7 => unsqueeze_3
#   getitem_8 => index_2
#   getitem_9 => index_3
#   index_select_1 => index_1
#   lag_positions => sub_1
#   new_ones => full_default
#   positions => add
#   sub_2 => sub_2
#   valid => select_4, select_5, slice_3
# Graph fragment:
#   %arg4_1 : Tensor "i64[12][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %index : Tensor "f32[32, 256, 52][14144, 52, 1]cuda:0" = PlaceHolder[target=index]
#   %arg3_1 : Tensor "i64[12][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %cat : Tensor "f32[32, 272, 52][14144, 52, 1]cuda:0" = PlaceHolder[target=cat]
#   %arg1_1 : Tensor "f32[32, 1, 1, 930][930, 930, 930, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %select_4 : Tensor "f32[32, 1, 930][930, 930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 0), kwargs = {})
#   %select_5 : Tensor "f32[32, 930][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_4, 1, 0), kwargs = {})
#   %slice_3 : Tensor "f32[32, 16][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%select_5, 1, -16, 9223372036854775807), kwargs = {})
#   %rev_1 : Tensor "f32[32, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%slice_3, [1]), kwargs = {})
#   %full_default : Tensor "f32[32, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([32, 256], 1), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_1 : Tensor "f32[32, 272][272, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%rev_1, %full_default], 1), kwargs = {})
#   %index_1 : Tensor "f32[32, 256, 12][3072, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index, [None, None, %arg4_1]), kwargs = {})
#   %iota : Tensor "i64[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (256,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add : Tensor "i64[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota, 16), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[1, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, 0), kwargs = {})
#   %add_1 : Tensor "i64[1, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_2, 1), kwargs = {})
#   %sub_1 : Tensor "i64[256, 12][12, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_1, %add_1), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[1, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg4_1, 0), kwargs = {})
#   %index_2 : Tensor "f32[32, 256, 12][3072, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat, [None, %sub_1, %unsqueeze_3]), kwargs = {})
#   %sub_2 : Tensor "f32[32, 256, 12][3072, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_1, %index_2), kwargs = {})
#   %index_3 : Tensor "f32[32, 256, 12][3072, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_1, [None, %sub_1]), kwargs = {})
#   %mul_1 : Tensor "f32[32, 256, 12][3072, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %index_3), kwargs = {})
#   return %mul_1
triton_poi_fused_add_arange_cat_flip_index_index_select_mul_new_ones_select_slice_sub_unsqueeze_2 = async_compile.triton('triton_poi_fused_add_arange_cat_flip_index_index_select_mul_new_ones_select_slice_sub_unsqueeze_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_cat_flip_index_index_select_mul_new_ones_select_slice_sub_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 786624}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_cat_flip_index_index_select_mul_new_ones_select_slice_sub_unsqueeze_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 12)
    x1 = ((xindex // 12) % 256)
    x2 = xindex // 3072
    x4 = xindex // 12
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp1 = (tl.full([XBLOCK], 52, tl.int32)).to(tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert((0 <= tmp4) & (tmp4 < 52), "index out of bounds: 0 <= tmp4 < 52")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 52*x1 + 14144*x2), None, eviction_policy='evict_last')
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 + tmp8
    tmp10 = (16 + x1).to(tl.int32)
    tmp11 = tmp10 - tmp9
    tmp12 = (tl.full([XBLOCK], 272, tl.int32)).to(tl.int32)
    tmp13 = tmp11 + tmp12
    tmp14 = tmp11 < 0
    tmp15 = tl.where(tmp14, tmp13, tmp11)
    tl.device_assert((0 <= tmp15) & (tmp15 < 272), "index out of bounds: 0 <= tmp15 < 272")
    tmp17 = tl.load(in_ptr3 + (tmp4 + 52*tmp15 + 14144*x2), None, eviction_policy='evict_last')
    tmp18 = tmp6 - tmp17
    tmp19 = (16 + x1).to(tl.int64)
    tmp20 = (tmp19).to(tl.int64)
    tmp21 = tmp20 - tmp9
    tmp22 = tmp21 + tmp12
    tmp23 = tmp21 < 0
    tmp24 = tl.where(tmp23, tmp22, tmp21)
    tl.device_assert((0 <= tmp24) & (tmp24 < 272), "index out of bounds: 0 <= tmp24 < 272")
    tmp26 = (tmp24).to(tl.int32)
    tmp27 = tl.full([1], 0, tl.int64)
    tmp28 = tmp26 >= tmp27
    tmp29 = (tmp24).to(tl.int64)
    tmp30 = (tmp29).to(tl.int64)
    tmp31 = tl.full([1], 16, tl.int64)
    tmp32 = tmp30 < tmp31
    tmp33 = tl.load(in_ptr4 + (929 + (-1)*(tmp24) + 930*x2), tmp32, eviction_policy='evict_last', other=0.0)
    tmp34 = tmp26 >= tmp31
    tmp35 = tl.full([1], 272, tl.int64)
    tmp36 = tmp26 < tmp35
    tmp37 = tl.full([1], 1.0, tl.float32)
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp34, tmp37, tmp38)
    tmp40 = tl.where(tmp32, tmp33, tmp39)
    tmp41 = tmp18 * tmp40
    tl.store(out_ptr0 + (x0 + 94*x4), tmp41, None)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/4s/c4sbb63jwoseeqmrwhywkbchctcb5h7col5aedkdophtg4voqlgd.py
# Topologically Sorted Source Nodes: [getitem_3, sub, valid, flip_1, new_ones, flags, getitem_4, change, index_select_2, averages], Original ATen: [aten.slice, aten.sub, aten.select, aten.flip, aten.new_ones, aten.cat, aten.unsqueeze, aten.mul, aten.index_select]
# Source node to ATen node mapping:
#   averages => mul_2
#   change => mul
#   flags => cat_1
#   flip_1 => rev_1
#   getitem_3 => slice_4
#   getitem_4 => slice_5, unsqueeze
#   index_select_2 => index_4
#   new_ones => full_default
#   sub => sub
#   valid => select_4, select_5, slice_3
# Graph fragment:
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "i64[82][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %index : Tensor "f32[32, 256, 52][14144, 52, 1]cuda:0" = PlaceHolder[target=index]
#   %cat : Tensor "f32[32, 272, 52][14144, 52, 1]cuda:0" = PlaceHolder[target=cat]
#   %arg1_1 : Tensor "f32[32, 1, 1, 930][930, 930, 930, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %slice_4 : Tensor "f32[32, 256, 52][14144, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, 1, 15, 271), kwargs = {})
#   %sub : Tensor "f32[32, 256, 52][13312, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index, %slice_4), kwargs = {})
#   %select_4 : Tensor "f32[32, 1, 930][930, 930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 0), kwargs = {})
#   %select_5 : Tensor "f32[32, 930][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_4, 1, 0), kwargs = {})
#   %slice_3 : Tensor "f32[32, 16][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%select_5, 1, -16, 9223372036854775807), kwargs = {})
#   %rev_1 : Tensor "f32[32, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%slice_3, [1]), kwargs = {})
#   %full_default : Tensor "f32[32, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([32, 256], 1), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_1 : Tensor "f32[32, 272][272, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%rev_1, %full_default], 1), kwargs = {})
#   %slice_5 : Tensor "f32[32, 256][272, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_1, 1, 15, 271), kwargs = {})
#   %unsqueeze : Tensor "f32[32, 256, 1][272, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_5, 2), kwargs = {})
#   %mul : Tensor "f32[32, 256, 52][13312, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze), kwargs = {})
#   %index_4 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul, [None, None, %arg6_1]), kwargs = {})
#   %mul_2 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg5_1, %index_4), kwargs = {})
#   return %mul_2
triton_poi_fused_cat_flip_index_select_mul_new_ones_select_slice_sub_unsqueeze_3 = async_compile.triton('triton_poi_fused_cat_flip_index_select_mul_new_ones_select_slice_sub_unsqueeze_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_flip_index_select_mul_new_ones_select_slice_sub_unsqueeze_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 5374936}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_flip_index_select_mul_new_ones_select_slice_sub_unsqueeze_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 671744
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 82)
    x1 = ((xindex // 82) % 256)
    x2 = xindex // 20992
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp2 = (tl.full([XBLOCK], 52, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert((0 <= tmp5) & (tmp5 < 52), "index out of bounds: 0 <= tmp5 < 52")
    tmp7 = tl.load(in_ptr2 + (tmp5 + 52*x1 + 14144*x2), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (780 + tmp5 + 52*x1 + 14144*x2), None, eviction_policy='evict_last')
    tmp9 = tmp7 - tmp8
    tmp10 = (15 + x1).to(tl.int32)
    tmp11 = tl.full([1], 0, tl.int64)
    tmp12 = tmp10 >= tmp11
    tmp13 = (15 + x1).to(tl.int64)
    tmp14 = (tmp13).to(tl.int64)
    tmp15 = tl.full([1], 16, tl.int64)
    tmp16 = tmp14 < tmp15
    tmp17 = tl.load(in_ptr4 + (929 + (-1)*(15 + x1) + 930*x2), tmp16, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp10 >= tmp15
    tmp19 = tl.full([1], 272, tl.int64)
    tmp20 = tmp10 < tmp19
    tmp21 = tl.full([1], 1.0, tl.float32)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp18, tmp21, tmp22)
    tmp24 = tl.where(tmp16, tmp17, tmp23)
    tmp25 = tmp9 * tmp24
    tmp26 = tmp0 * tmp25
    tl.store(out_ptr0 + (x3), tmp26, None)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/rx/crx53ndsvtyhp4ktxut2fy32j2cb5lld4voxm7pjbpp5qmklsgjg.py
# Topologically Sorted Source Nodes: [getitem_10, getitem_11, beta, getitem_12, mul_3, add_2, averages_1, getitem_14, pow_2, getitem_15, mul_4, add_3], Original ATen: [aten.slice, aten.rsub, aten.mul, aten.add, aten.cat, aten.pow]
# Source node to ATen node mapping:
#   add_2 => add_2
#   add_3 => add_3
#   averages_1 => cat_2
#   beta => sub_3
#   getitem_10 => slice_6
#   getitem_11 => slice_7
#   getitem_12 => slice_8
#   getitem_14 => slice_10
#   getitem_15 => slice_11
#   mul_3 => mul_3
#   mul_4 => mul_4
#   pow_2 => pow_2
# Graph fragment:
#   %mul_2 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=mul_2]
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %slice_6 : Tensor "f32[32, 1, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_2, 1, 0, 1), kwargs = {})
#   %slice_7 : Tensor "f32[32, 255, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_2, 1, 1, 9223372036854775807), kwargs = {})
#   %sub_3 : Tensor "f32[82][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg5_1), kwargs = {})
#   %slice_8 : Tensor "f32[32, 255, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_2, 1, 0, -1), kwargs = {})
#   %mul_3 : Tensor "f32[32, 255, 82][20910, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %slice_8), kwargs = {})
#   %add_2 : Tensor "f32[32, 255, 82][20910, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_7, %mul_3), kwargs = {})
#   %cat_2 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_6, %add_2], 1), kwargs = {})
#   %slice_10 : Tensor "f32[32, 254, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_2, 1, 2, 9223372036854775807), kwargs = {})
#   %pow_2 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 2), kwargs = {})
#   %slice_11 : Tensor "f32[32, 254, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_2, 1, 0, -2), kwargs = {})
#   %mul_4 : Tensor "f32[32, 254, 82][20828, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_2, %slice_11), kwargs = {})
#   %add_3 : Tensor "f32[32, 254, 82][20828, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_10, %mul_4), kwargs = {})
#   return %add_3
triton_poi_fused_add_cat_mul_pow_rsub_slice_4 = async_compile.triton('triton_poi_fused_add_cat_mul_pow_rsub_slice_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_mul_pow_rsub_slice_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 16006728}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_pow_rsub_slice_4(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 666496
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 82) % 254)
    x0 = (xindex % 82)
    x2 = xindex // 20828
    x3 = (xindex % 20828)
    tmp21 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp0 = (2 + x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (2 + x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 20992*x2), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 256, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (82 + x0 + 82*(1 + x1) + 20992*x2), tmp8 & xmask, other=0.0)
    tmp12 = tl.load(in_ptr1 + (x0), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.full([1], 1.0, tl.float32)
    tmp14 = tmp13 - tmp12
    tmp15 = tl.load(in_ptr0 + (x0 + 82*(1 + x1) + 20992*x2), tmp8 & xmask, other=0.0)
    tmp16 = tmp14 * tmp15
    tmp17 = tmp11 + tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp8, tmp17, tmp18)
    tmp20 = tl.where(tmp6, tmp7, tmp19)
    tmp22 = tl.full([1], 1.0, tl.float32)
    tmp23 = tmp22 - tmp21
    tmp24 = tmp23 * tmp23
    tmp25 = (x1).to(tl.int32)
    tmp26 = tmp25 >= tmp1
    tmp27 = (x1).to(tl.int64)
    tmp28 = (tmp27).to(tl.int64)
    tmp29 = tmp28 < tmp5
    tmp30 = tl.load(in_ptr0 + (x0 + 20992*x2), tmp29 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp25 >= tmp5
    tmp32 = tmp25 < tmp9
    tmp33 = tl.load(in_ptr0 + (82 + x0 + 82*((-1) + x1) + 20992*x2), tmp31 & xmask, other=0.0)
    tmp34 = tl.load(in_ptr1 + (x0), tmp31 & xmask, eviction_policy='evict_last', other=0.0)
    tmp35 = tl.full([1], 1.0, tl.float32)
    tmp36 = tmp35 - tmp34
    tmp37 = tl.load(in_ptr0 + (x0 + 82*((-1) + x1) + 20992*x2), tmp31 & xmask, other=0.0)
    tmp38 = tmp36 * tmp37
    tmp39 = tmp33 + tmp38
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp31, tmp39, tmp40)
    tmp42 = tl.where(tmp29, tmp30, tmp41)
    tmp43 = tmp24 * tmp42
    tmp44 = tmp20 + tmp43
    tl.store(out_ptr0 + (x3 + 20832*x2), tmp44, xmask)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/4k/c4kynl73mcazo6f6oqhjtbrc4xezipis3nsv7baavrzt3j2xsyn5.py
# Topologically Sorted Source Nodes: [getitem_10, getitem_11, beta, getitem_12, mul_3, add_2, averages_1, getitem_13, averages_2], Original ATen: [aten.slice, aten.rsub, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   add_2 => add_2
#   averages_1 => cat_2
#   averages_2 => cat_3
#   beta => sub_3
#   getitem_10 => slice_6
#   getitem_11 => slice_7
#   getitem_12 => slice_8
#   getitem_13 => slice_9
#   mul_3 => mul_3
# Graph fragment:
#   %mul_2 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=mul_2]
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %add_3 : Tensor "f32[32, 254, 82][20832, 82, 1]cuda:0" = PlaceHolder[target=add_3]
#   %slice_6 : Tensor "f32[32, 1, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_2, 1, 0, 1), kwargs = {})
#   %slice_7 : Tensor "f32[32, 255, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_2, 1, 1, 9223372036854775807), kwargs = {})
#   %sub_3 : Tensor "f32[82][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg5_1), kwargs = {})
#   %slice_8 : Tensor "f32[32, 255, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_2, 1, 0, -1), kwargs = {})
#   %mul_3 : Tensor "f32[32, 255, 82][20910, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %slice_8), kwargs = {})
#   %add_2 : Tensor "f32[32, 255, 82][20910, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_7, %mul_3), kwargs = {})
#   %cat_2 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_6, %add_2], 1), kwargs = {})
#   %slice_9 : Tensor "f32[32, 2, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_2, 1, 0, 2), kwargs = {})
#   %cat_3 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_9, %add_3], 1), kwargs = {})
#   return %cat_3
triton_poi_fused_add_cat_mul_rsub_slice_5 = async_compile.triton('triton_poi_fused_add_cat_mul_rsub_slice_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_mul_rsub_slice_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 13424712}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_rsub_slice_5(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 671744
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 82) % 256)
    x0 = (xindex % 82)
    x2 = xindex // 20992
    x3 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 2, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x1).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x1).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0 + 20992*x2), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp7 >= tmp12
    tmp17 = tl.full([1], 256, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr0 + (82 + x0 + 82*((-1) + (x1)) + 20992*x2), tmp19, other=0.0)
    tmp21 = tl.load(in_ptr1 + (x0), tmp19, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.full([1], 1.0, tl.float32)
    tmp23 = tmp22 - tmp21
    tmp24 = tl.load(in_ptr0 + (x0 + 82*((-1) + (x1)) + 20992*x2), tmp19, other=0.0)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp20 + tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp19, tmp26, tmp27)
    tmp29 = tl.where(tmp13, tmp15, tmp28)
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp6, tmp29, tmp30)
    tmp32 = tmp0 >= tmp5
    tmp33 = tl.full([1], 256, tl.int64)
    tmp34 = tmp0 < tmp33
    tmp35 = tl.load(in_ptr2 + (x0 + 82*((-2) + x1) + 20832*x2), tmp32, other=0.0)
    tmp36 = tl.where(tmp6, tmp31, tmp35)
    tl.store(out_ptr0 + (x3), tmp36, None)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/ot/cot7m3efwh3fgo56aeuw5ot2ruoota2uulel27p26w452ldsevi2.py
# Topologically Sorted Source Nodes: [beta, getitem_16, getitem_17, pow_3, getitem_18, mul_5, add_4, averages_3, getitem_20, pow_4, getitem_21, mul_6, add_5], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   add_4 => add_4
#   add_5 => add_5
#   averages_3 => cat_4
#   beta => sub_3
#   getitem_16 => slice_12
#   getitem_17 => slice_13
#   getitem_18 => slice_14
#   getitem_20 => slice_16
#   getitem_21 => slice_17
#   mul_5 => mul_5
#   mul_6 => mul_6
#   pow_3 => pow_3
#   pow_4 => pow_4
# Graph fragment:
#   %cat_3 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %sub_3 : Tensor "f32[82][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg5_1), kwargs = {})
#   %slice_12 : Tensor "f32[32, 4, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 0, 4), kwargs = {})
#   %slice_13 : Tensor "f32[32, 252, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 4, 9223372036854775807), kwargs = {})
#   %pow_3 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 4), kwargs = {})
#   %slice_14 : Tensor "f32[32, 252, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 0, -4), kwargs = {})
#   %mul_5 : Tensor "f32[32, 252, 82][20664, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_3, %slice_14), kwargs = {})
#   %add_4 : Tensor "f32[32, 252, 82][20664, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_13, %mul_5), kwargs = {})
#   %cat_4 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_12, %add_4], 1), kwargs = {})
#   %slice_16 : Tensor "f32[32, 248, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_4, 1, 8, 9223372036854775807), kwargs = {})
#   %pow_4 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 8), kwargs = {})
#   %slice_17 : Tensor "f32[32, 248, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_4, 1, 0, -8), kwargs = {})
#   %mul_6 : Tensor "f32[32, 248, 82][20336, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_4, %slice_17), kwargs = {})
#   %add_5 : Tensor "f32[32, 248, 82][20336, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_16, %mul_6), kwargs = {})
#   return %add_5
triton_poi_fused_add_cat_mul_pow_rsub_slice_6 = async_compile.triton('triton_poi_fused_add_cat_mul_pow_rsub_slice_6', '''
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
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/oa/coam753egkxmseik72x4f4wxy2ighb4m3cn2ulrj4yodfmzjz26p.py
# Topologically Sorted Source Nodes: [beta, getitem_16, getitem_17, pow_3, getitem_18, mul_5, add_4, averages_3, getitem_19, averages_4], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   add_4 => add_4
#   averages_3 => cat_4
#   averages_4 => cat_5
#   beta => sub_3
#   getitem_16 => slice_12
#   getitem_17 => slice_13
#   getitem_18 => slice_14
#   getitem_19 => slice_15
#   mul_5 => mul_5
#   pow_3 => pow_3
# Graph fragment:
#   %cat_3 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %add_5 : Tensor "f32[32, 248, 82][20352, 82, 1]cuda:0" = PlaceHolder[target=add_5]
#   %sub_3 : Tensor "f32[82][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg5_1), kwargs = {})
#   %slice_12 : Tensor "f32[32, 4, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 0, 4), kwargs = {})
#   %slice_13 : Tensor "f32[32, 252, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 4, 9223372036854775807), kwargs = {})
#   %pow_3 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 4), kwargs = {})
#   %slice_14 : Tensor "f32[32, 252, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 0, -4), kwargs = {})
#   %mul_5 : Tensor "f32[32, 252, 82][20664, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_3, %slice_14), kwargs = {})
#   %add_4 : Tensor "f32[32, 252, 82][20664, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_13, %mul_5), kwargs = {})
#   %cat_4 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_12, %add_4], 1), kwargs = {})
#   %slice_15 : Tensor "f32[32, 8, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_4, 1, 0, 8), kwargs = {})
#   %cat_5 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_15, %add_5], 1), kwargs = {})
#   return %cat_5
triton_poi_fused_add_cat_mul_pow_rsub_slice_7 = async_compile.triton('triton_poi_fused_add_cat_mul_pow_rsub_slice_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_mul_pow_rsub_slice_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 16038216}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_pow_rsub_slice_7(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 671744
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 82) % 256)
    x0 = (xindex % 82)
    x2 = xindex // 20992
    x3 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 8, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (x1).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (x1).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 4, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0 + 82*(x1) + 20992*x2), tmp14, other=0.0)
    tmp16 = tmp7 >= tmp12
    tmp17 = tl.full([1], 256, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr0 + (328 + x0 + 82*((-4) + (x1)) + 20992*x2), tmp19, other=0.0)
    tmp21 = tl.load(in_ptr1 + (x0), tmp19, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.full([1], 1.0, tl.float32)
    tmp23 = tmp22 - tmp21
    tmp24 = tmp23 * tmp23
    tmp25 = tmp24 * tmp24
    tmp26 = tl.load(in_ptr0 + (x0 + 82*((-4) + (x1)) + 20992*x2), tmp19, other=0.0)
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
    tmp37 = tl.load(in_ptr2 + (x0 + 82*((-8) + x1) + 20352*x2), tmp34, other=0.0)
    tmp38 = tl.where(tmp6, tmp33, tmp37)
    tl.store(out_ptr0 + (x3), tmp38, None)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/sy/csy65243m4quxsxznpoc6j36tipbmhbyeh5pdc5ihfk76445de6d.py
# Topologically Sorted Source Nodes: [beta, getitem_22, getitem_23, pow_5, getitem_24, mul_7, add_6, averages_5, getitem_26, pow_6, getitem_27, mul_8, add_7], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   add_6 => add_6
#   add_7 => add_7
#   averages_5 => cat_6
#   beta => sub_3
#   getitem_22 => slice_18
#   getitem_23 => slice_19
#   getitem_24 => slice_20
#   getitem_26 => slice_22
#   getitem_27 => slice_23
#   mul_7 => mul_7
#   mul_8 => mul_8
#   pow_5 => pow_5
#   pow_6 => pow_6
# Graph fragment:
#   %cat_5 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %sub_3 : Tensor "f32[82][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg5_1), kwargs = {})
#   %slice_18 : Tensor "f32[32, 16, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_5, 1, 0, 16), kwargs = {})
#   %slice_19 : Tensor "f32[32, 240, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_5, 1, 16, 9223372036854775807), kwargs = {})
#   %pow_5 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 16), kwargs = {})
#   %slice_20 : Tensor "f32[32, 240, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_5, 1, 0, -16), kwargs = {})
#   %mul_7 : Tensor "f32[32, 240, 82][19680, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_5, %slice_20), kwargs = {})
#   %add_6 : Tensor "f32[32, 240, 82][19680, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_19, %mul_7), kwargs = {})
#   %cat_6 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_18, %add_6], 1), kwargs = {})
#   %slice_22 : Tensor "f32[32, 224, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 32, 9223372036854775807), kwargs = {})
#   %pow_6 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 32), kwargs = {})
#   %slice_23 : Tensor "f32[32, 224, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 0, -32), kwargs = {})
#   %mul_8 : Tensor "f32[32, 224, 82][18368, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_6, %slice_23), kwargs = {})
#   %add_7 : Tensor "f32[32, 224, 82][18368, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_22, %mul_8), kwargs = {})
#   return %add_7
triton_poi_fused_add_cat_mul_pow_rsub_slice_8 = async_compile.triton('triton_poi_fused_add_cat_mul_pow_rsub_slice_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_mul_pow_rsub_slice_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 14106952}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_pow_rsub_slice_8(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 587776
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 82) % 224)
    x0 = (xindex % 82)
    x2 = xindex // 18368
    x3 = xindex
    tmp25 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp0 = (32 + x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (32 + x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 16, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 82*(32 + x1) + 20992*x2), tmp6 & xmask, other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 256, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (1312 + x0 + 82*(16 + x1) + 20992*x2), tmp8 & xmask, other=0.0)
    tmp12 = tl.load(in_ptr1 + (x0), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.full([1], 1.0, tl.float32)
    tmp14 = tmp13 - tmp12
    tmp15 = tmp14 * tmp14
    tmp16 = tmp15 * tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tmp17 * tmp17
    tmp19 = tl.load(in_ptr0 + (x0 + 82*(16 + x1) + 20992*x2), tmp8 & xmask, other=0.0)
    tmp20 = tmp18 * tmp19
    tmp21 = tmp11 + tmp20
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp8, tmp21, tmp22)
    tmp24 = tl.where(tmp6, tmp7, tmp23)
    tmp26 = tl.full([1], 1.0, tl.float32)
    tmp27 = tmp26 - tmp25
    tmp28 = tl.full([1], 32.0, tl.float32)
    tmp29 = libdevice.pow(tmp27, tmp28)
    tmp30 = (x1).to(tl.int32)
    tmp31 = tmp30 >= tmp1
    tmp32 = (x1).to(tl.int64)
    tmp33 = (tmp32).to(tl.int64)
    tmp34 = tmp33 < tmp5
    tmp35 = tl.load(in_ptr0 + (x0 + 82*(x1) + 20992*x2), tmp34 & xmask, other=0.0)
    tmp36 = tmp30 >= tmp5
    tmp37 = tmp30 < tmp9
    tmp38 = tl.load(in_ptr0 + (1312 + x0 + 82*((-16) + x1) + 20992*x2), tmp36 & xmask, other=0.0)
    tmp39 = tl.load(in_ptr1 + (x0), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp40 = tl.full([1], 1.0, tl.float32)
    tmp41 = tmp40 - tmp39
    tmp42 = tmp41 * tmp41
    tmp43 = tmp42 * tmp42
    tmp44 = tmp43 * tmp43
    tmp45 = tmp44 * tmp44
    tmp46 = tl.load(in_ptr0 + (x0 + 82*((-16) + x1) + 20992*x2), tmp36 & xmask, other=0.0)
    tmp47 = tmp45 * tmp46
    tmp48 = tmp38 + tmp47
    tmp49 = tl.full(tmp48.shape, 0.0, tmp48.dtype)
    tmp50 = tl.where(tmp36, tmp48, tmp49)
    tmp51 = tl.where(tmp34, tmp35, tmp50)
    tmp52 = tmp29 * tmp51
    tmp53 = tmp24 + tmp52
    tl.store(out_ptr0 + (x3), tmp53, xmask)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/37/c37o2nhfmik6ytrd3qy7d47cxvdm5vuggkrmol3sadunvwasrhi6.py
# Topologically Sorted Source Nodes: [beta, getitem_22, getitem_23, pow_5, getitem_24, mul_7, add_6, averages_5, getitem_25, averages_6], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   add_6 => add_6
#   averages_5 => cat_6
#   averages_6 => cat_7
#   beta => sub_3
#   getitem_22 => slice_18
#   getitem_23 => slice_19
#   getitem_24 => slice_20
#   getitem_25 => slice_21
#   mul_7 => mul_7
#   pow_5 => pow_5
# Graph fragment:
#   %cat_5 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %add_7 : Tensor "f32[32, 224, 82][18368, 82, 1]cuda:0" = PlaceHolder[target=add_7]
#   %sub_3 : Tensor "f32[82][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg5_1), kwargs = {})
#   %slice_18 : Tensor "f32[32, 16, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_5, 1, 0, 16), kwargs = {})
#   %slice_19 : Tensor "f32[32, 240, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_5, 1, 16, 9223372036854775807), kwargs = {})
#   %pow_5 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 16), kwargs = {})
#   %slice_20 : Tensor "f32[32, 240, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_5, 1, 0, -16), kwargs = {})
#   %mul_7 : Tensor "f32[32, 240, 82][19680, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_5, %slice_20), kwargs = {})
#   %add_6 : Tensor "f32[32, 240, 82][19680, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_19, %mul_7), kwargs = {})
#   %cat_6 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_18, %add_6], 1), kwargs = {})
#   %slice_21 : Tensor "f32[32, 32, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 0, 32), kwargs = {})
#   %cat_7 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_21, %add_7], 1), kwargs = {})
#   return %cat_7
triton_poi_fused_add_cat_mul_pow_rsub_slice_9 = async_compile.triton('triton_poi_fused_add_cat_mul_pow_rsub_slice_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_mul_pow_rsub_slice_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 15786312}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_pow_rsub_slice_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 671744
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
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
    tmp15 = tl.load(in_ptr0 + (x0 + 82*(x1) + 20992*x2), tmp14, other=0.0)
    tmp16 = tmp7 >= tmp12
    tmp17 = tl.full([1], 256, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr0 + (1312 + x0 + 82*((-16) + (x1)) + 20992*x2), tmp19, other=0.0)
    tmp21 = tl.load(in_ptr1 + (x0), tmp19, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.full([1], 1.0, tl.float32)
    tmp23 = tmp22 - tmp21
    tmp24 = tmp23 * tmp23
    tmp25 = tmp24 * tmp24
    tmp26 = tmp25 * tmp25
    tmp27 = tmp26 * tmp26
    tmp28 = tl.load(in_ptr0 + (x0 + 82*((-16) + (x1)) + 20992*x2), tmp19, other=0.0)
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
    tmp39 = tl.load(in_ptr2 + (x0 + 82*((-32) + x1) + 18368*x2), tmp36, other=0.0)
    tmp40 = tl.where(tmp6, tmp35, tmp39)
    tl.store(out_ptr0 + (x3), tmp40, None)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/ps/cpsi3c3ni6ug3yj7ihjlkqk5kcht4gyupd3rzivgsjcj52jygkbt.py
# Topologically Sorted Source Nodes: [beta, getitem_28, getitem_29, pow_7, getitem_30, mul_9, add_8, averages_7, getitem_32, pow_8, getitem_33, mul_10, add_9], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   add_8 => add_8
#   add_9 => add_9
#   averages_7 => cat_8
#   beta => sub_3
#   getitem_28 => slice_24
#   getitem_29 => slice_25
#   getitem_30 => slice_26
#   getitem_32 => slice_28
#   getitem_33 => slice_29
#   mul_10 => mul_10
#   mul_9 => mul_9
#   pow_7 => pow_7
#   pow_8 => pow_8
# Graph fragment:
#   %cat_7 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %sub_3 : Tensor "f32[82][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg5_1), kwargs = {})
#   %slice_24 : Tensor "f32[32, 64, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 0, 64), kwargs = {})
#   %slice_25 : Tensor "f32[32, 192, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 64, 9223372036854775807), kwargs = {})
#   %pow_7 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 64), kwargs = {})
#   %slice_26 : Tensor "f32[32, 192, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 0, -64), kwargs = {})
#   %mul_9 : Tensor "f32[32, 192, 82][15744, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_7, %slice_26), kwargs = {})
#   %add_8 : Tensor "f32[32, 192, 82][15744, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_25, %mul_9), kwargs = {})
#   %cat_8 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_24, %add_8], 1), kwargs = {})
#   %slice_28 : Tensor "f32[32, 128, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_8, 1, 128, 9223372036854775807), kwargs = {})
#   %pow_8 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 128), kwargs = {})
#   %slice_29 : Tensor "f32[32, 128, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_8, 1, 0, -128), kwargs = {})
#   %mul_10 : Tensor "f32[32, 128, 82][10496, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_8, %slice_29), kwargs = {})
#   %add_9 : Tensor "f32[32, 128, 82][10496, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_28, %mul_10), kwargs = {})
#   return %add_9
triton_poi_fused_add_cat_mul_pow_rsub_slice_10 = async_compile.triton('triton_poi_fused_add_cat_mul_pow_rsub_slice_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_mul_pow_rsub_slice_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 8061256}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_pow_rsub_slice_10(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 335872
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 82) % 128)
    x0 = (xindex % 82)
    x2 = xindex // 10496
    x3 = xindex
    tmp23 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp0 = (128 + x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (128 + x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 64, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 82*(128 + x1) + 20992*x2), tmp6, other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 256, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (5248 + x0 + 82*(64 + x1) + 20992*x2), tmp8, other=0.0)
    tmp12 = tl.load(in_ptr1 + (x0), tmp8, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.full([1], 1.0, tl.float32)
    tmp14 = tmp13 - tmp12
    tmp15 = tl.full([1], 64.0, tl.float32)
    tmp16 = libdevice.pow(tmp14, tmp15)
    tmp17 = tl.load(in_ptr0 + (x0 + 82*(64 + x1) + 20992*x2), tmp8, other=0.0)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp11 + tmp18
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp8, tmp19, tmp20)
    tmp22 = tl.where(tmp6, tmp7, tmp21)
    tmp24 = tl.full([1], 1.0, tl.float32)
    tmp25 = tmp24 - tmp23
    tmp26 = tl.full([1], 128.0, tl.float32)
    tmp27 = libdevice.pow(tmp25, tmp26)
    tmp28 = (x1).to(tl.int32)
    tmp29 = tmp28 >= tmp1
    tmp30 = (x1).to(tl.int64)
    tmp31 = (tmp30).to(tl.int64)
    tmp32 = tmp31 < tmp5
    tmp33 = tl.load(in_ptr0 + (x0 + 82*(x1) + 20992*x2), tmp32, other=0.0)
    tmp34 = tmp28 >= tmp5
    tmp35 = tmp28 < tmp9
    tmp36 = tl.load(in_ptr0 + (5248 + x0 + 82*((-64) + x1) + 20992*x2), tmp34, other=0.0)
    tmp37 = tl.load(in_ptr1 + (x0), tmp34, eviction_policy='evict_last', other=0.0)
    tmp38 = tl.full([1], 1.0, tl.float32)
    tmp39 = tmp38 - tmp37
    tmp40 = tl.full([1], 64.0, tl.float32)
    tmp41 = libdevice.pow(tmp39, tmp40)
    tmp42 = tl.load(in_ptr0 + (x0 + 82*((-64) + x1) + 20992*x2), tmp34, other=0.0)
    tmp43 = tmp41 * tmp42
    tmp44 = tmp36 + tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp34, tmp44, tmp45)
    tmp47 = tl.where(tmp32, tmp33, tmp46)
    tmp48 = tmp27 * tmp47
    tmp49 = tmp22 + tmp48
    tl.store(out_ptr0 + (x3), tmp49, None)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/me/cmeysm4xl73d3v7yyvbswsnp5mqk7z7beidfnc6uauvu4iddj7f3.py
# Topologically Sorted Source Nodes: [beta, getitem_28, getitem_29, pow_7, getitem_30, mul_9, add_8, averages_7, getitem_31, averages_8, getitem_34, arange_1, getitem_35, powers, getitem_36, average, getitem_37, mul_11, averages_9], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat, aten.unsqueeze, aten.arange, aten.select]
# Source node to ATen node mapping:
#   add_8 => add_8
#   arange_1 => iota_1
#   average => select_2, select_3, slice_2
#   averages_7 => cat_8
#   averages_8 => cat_9
#   averages_9 => add_10
#   beta => sub_3
#   getitem_28 => slice_24
#   getitem_29 => slice_25
#   getitem_30 => slice_26
#   getitem_31 => slice_27
#   getitem_34 => unsqueeze_4
#   getitem_35 => unsqueeze_5
#   getitem_36 => unsqueeze_6
#   getitem_37 => unsqueeze_7
#   mul_11 => mul_11
#   mul_9 => mul_9
#   pow_7 => pow_7
#   powers => pow_9
# Graph fragment:
#   %cat_7 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %arg5_1 : Tensor "f32[82][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %add_9 : Tensor "f32[32, 128, 82][10496, 82, 1]cuda:0" = PlaceHolder[target=add_9]
#   %cat_9 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0" = PlaceHolder[target=cat_9]
#   %arg1_1 : Tensor "f32[32, 1, 1, 930][930, 930, 930, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sub_3 : Tensor "f32[82][1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %arg5_1), kwargs = {})
#   %slice_24 : Tensor "f32[32, 64, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 0, 64), kwargs = {})
#   %slice_25 : Tensor "f32[32, 192, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 64, 9223372036854775807), kwargs = {})
#   %pow_7 : Tensor "f32[82][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_3, 64), kwargs = {})
#   %slice_26 : Tensor "f32[32, 192, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 0, -64), kwargs = {})
#   %mul_9 : Tensor "f32[32, 192, 82][15744, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_7, %slice_26), kwargs = {})
#   %add_8 : Tensor "f32[32, 192, 82][15744, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_25, %mul_9), kwargs = {})
#   %cat_8 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_24, %add_8], 1), kwargs = {})
#   %slice_27 : Tensor "f32[32, 128, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_8, 1, 0, 128), kwargs = {})
#   %cat_9 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_27, %add_9], 1), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 82][82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_3, 0), kwargs = {})
#   %iota_1 : Tensor "i64[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (256,), kwargs = {start: 1, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_5 : Tensor "i64[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 1), kwargs = {})
#   %pow_9 : Tensor "f32[256, 82][82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%unsqueeze_4, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[1, 256, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%pow_9, 0), kwargs = {})
#   %select_2 : Tensor "f32[32, 1, 930][930, 930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 0), kwargs = {})
#   %select_3 : Tensor "f32[32, 930][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_2, 1, 0), kwargs = {})
#   %slice_2 : Tensor "f32[32, 82][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%select_3, 1, 832, -16), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[32, 1, 82][930, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_2, 1), kwargs = {})
#   %mul_11 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_6, %unsqueeze_7), kwargs = {})
#   %add_10 : Tensor "f32[32, 256, 82][20992, 82, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_9, %mul_11), kwargs = {})
#   return %cat_9,%add_10
triton_poi_fused_add_arange_cat_mul_pow_rsub_select_slice_unsqueeze_11 = async_compile.triton('triton_poi_fused_add_arange_cat_mul_pow_rsub_select_slice_unsqueeze_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_cat_mul_pow_rsub_select_slice_unsqueeze_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 14789192}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_cat_mul_pow_rsub_select_slice_unsqueeze_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 671744
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 82) % 256)
    x0 = (xindex % 82)
    x2 = xindex // 20992
    x3 = xindex
    x4 = xindex // 82
    tmp39 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr3 + (832 + x0 + 930*x2), None, eviction_policy='evict_last')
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
    tmp15 = tl.load(in_ptr0 + (x0 + 82*(x1) + 20992*x2), tmp14, other=0.0)
    tmp16 = tmp7 >= tmp12
    tmp17 = tl.full([1], 256, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr0 + (5248 + x0 + 82*((-64) + (x1)) + 20992*x2), tmp19, other=0.0)
    tmp21 = tl.load(in_ptr1 + (x0), tmp19, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.full([1], 1.0, tl.float32)
    tmp23 = tmp22 - tmp21
    tmp24 = tl.full([1], 64.0, tl.float32)
    tmp25 = libdevice.pow(tmp23, tmp24)
    tmp26 = tl.load(in_ptr0 + (x0 + 82*((-64) + (x1)) + 20992*x2), tmp19, other=0.0)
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
    tmp37 = tl.load(in_ptr2 + (x0 + 82*((-128) + x1) + 10496*x2), tmp34, other=0.0)
    tmp38 = tl.where(tmp6, tmp33, tmp37)
    tmp40 = tl.full([1], 1.0, tl.float32)
    tmp41 = tmp40 - tmp39
    tmp42 = (1 + x1).to(tl.float32)
    tmp43 = (tmp42).to(tl.float32)
    tmp44 = libdevice.pow(tmp41, tmp43)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp38 + tmp46
    tl.store(out_ptr1 + (x0 + 94*x4), tmp47, None)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/dp/cdpxz33lkw267wyafupvz5ol2fkvcchwlkc6m5lhmdapzpb4zcwd.py
# Topologically Sorted Source Nodes: [valid, flip_1, new_ones, flags, getitem_38, flip_2, next_history, getitem_40, getitem_39, next_valid, next_state], Original ATen: [aten.select, aten.slice, aten.flip, aten.new_ones, aten.cat, aten.view]
# Source node to ATen node mapping:
#   flags => cat_1
#   flip_1 => rev_1
#   flip_2 => rev_2
#   getitem_38 => slice_30
#   getitem_39 => slice_31
#   getitem_40 => select_6
#   new_ones => full_default
#   next_history => view_1
#   next_state => cat_11
#   next_valid => rev_3
#   valid => select_4, select_5, slice_3
# Graph fragment:
#   %cat : Tensor "f32[32, 272, 52][14144, 52, 1]cuda:0" = PlaceHolder[target=cat]
#   %add_10 : Tensor "f32[32, 256, 82][24064, 94, 1]cuda:0" = PlaceHolder[target=add_10]
#   %arg1_1 : Tensor "f32[32, 1, 1, 930][930, 930, 930, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %select_4 : Tensor "f32[32, 1, 930][930, 930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%arg1_1, 1, 0), kwargs = {})
#   %select_5 : Tensor "f32[32, 930][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_4, 1, 0), kwargs = {})
#   %slice_3 : Tensor "f32[32, 16][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%select_5, 1, -16, 9223372036854775807), kwargs = {})
#   %rev_1 : Tensor "f32[32, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%slice_3, [1]), kwargs = {})
#   %full_default : Tensor "f32[32, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([32, 256], 1), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %cat_1 : Tensor "f32[32, 272][272, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%rev_1, %full_default], 1), kwargs = {})
#   %slice_30 : Tensor "f32[32, 16, 52][14144, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, 1, -16, 9223372036854775807), kwargs = {})
#   %rev_2 : Tensor "f32[32, 16, 52][832, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%slice_30, [1]), kwargs = {})
#   %view_1 : Tensor "f32[32, 832][832, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%rev_2, [32, -1]), kwargs = {})
#   %select_6 : Tensor "f32[32, 82][20992, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_10, 1, -1), kwargs = {})
#   %slice_31 : Tensor "f32[32, 16][272, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_1, 1, -16, 9223372036854775807), kwargs = {})
#   %rev_3 : Tensor "f32[32, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.rev.default](args = (%slice_31, [1]), kwargs = {})
#   %cat_11 : Tensor "f32[32, 930][930, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_1, %select_6, %rev_3], 1), kwargs = {})
#   return %cat_11
triton_poi_fused_cat_flip_new_ones_select_slice_view_12 = async_compile.triton('triton_poi_fused_cat_flip_new_ones_select_slice_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_flip_new_ones_select_slice_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 595200}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_flip_new_ones_select_slice_view_12(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 29760
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 930)
    x1 = xindex // 930
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 832, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (14092 + (-52)*((((x0) // 52) % 16)) + 14144*x1 + (((x0) % 52))), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1], 914, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr1 + (23970 + 24064*x1 + ((-832) + x0)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp0 >= tmp9
    tmp14 = tl.full([1], 930, tl.int64)
    tmp15 = tmp0 < tmp14
    tmp16 = (271 + (-1)*((-914) + x0)).to(tl.int32)
    tmp17 = tl.full([1], 0, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = (271 + (-1)*((-914) + x0)).to(tl.int64)
    tmp20 = (tmp19).to(tl.int64)
    tmp21 = tl.full([1], 16, tl.int64)
    tmp22 = tmp20 < tmp21
    tmp23 = tmp22 & tmp13
    tmp24 = tl.load(in_ptr2 + (929 + (-1)*(271 + (-1)*((-914) + x0)) + 930*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tmp16 >= tmp21
    tmp26 = tl.full([1], 272, tl.int64)
    tmp27 = tmp16 < tmp26
    tmp28 = tmp25 & tmp13
    tmp29 = tl.full([1], 1.0, tl.float32)
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp28, tmp29, tmp30)
    tmp32 = tl.where(tmp22, tmp24, tmp31)
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp13, tmp32, tmp33)
    tmp35 = tl.where(tmp11, tmp12, tmp34)
    tmp36 = tl.where(tmp6, tmp7, tmp35)
    tl.store(out_ptr0 + (x2), tmp36, xmask)
''', device_str='cuda')


# kernel path: /home/andrey/Documents/wunder-connectome/outputs/deeplob-v5-weighted-mse-full-e2-cuda-20261106/inductor-cache/5h/c5huzmhzedxplcagngkh2xk6axrowljp6sobbxbyeipn5owx57mf.py
# Topologically Sorted Source Nodes: [result], Original ATen: [aten.index_select]
# Source node to ATen node mapping:
#   result => index_5
# Graph fragment:
#   %arg7_1 : Tensor "i64[94][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %cat_10 : Tensor "f32[32, 256, 94][24064, 94, 1]cuda:0" = PlaceHolder[target=cat_10]
#   %index_5 : Tensor "f32[32, 256, 94][24064, 94, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_10, [None, None, %arg7_1]), kwargs = {})
#   return %index_5
triton_poi_fused_index_select_13 = async_compile.triton('triton_poi_fused_index_select_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=16, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_index_select_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 6161136}, 'backend_hash': 'AC46575B1351A648C125447A131E182C9AA2F39CAFBB6BA7C39A0D686CF1F7AB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_index_select_13(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 770048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 94)
    x1 = xindex // 94
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = (tl.full([XBLOCK], 94, tl.int32)).to(tl.int32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp0 < 0
    tmp4 = tl.where(tmp3, tmp2, tmp0)
    tl.device_assert((0 <= tmp4) & (tmp4 < 94), "index out of bounds: 0 <= tmp4 < 94")
    tmp6 = tl.load(in_ptr1 + (tmp4 + 94*x1), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x2), tmp6, None)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1 = args
        args.clear()
        assert_size_stride(arg1_1, (32, 1, 1, 930), (930, 930, 930, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf2 = empty_strided_cuda((32, 272, 52), (14144, 52, 1), torch.float32)
            buf0 = reinterpret_tensor(buf2, (32, 16, 52), (14144, 52, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem, history, flip], Original ATen: [aten.select, aten.slice, aten.view, aten.flip]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_flip_select_slice_view_0.run(arg1_1, buf0, 26624, stream=raw_stream0)
            assert_size_stride_grouped((arg2_1, arg0_1), ((52, ), (32, 256, 112)), ((1, ), (28672, 112, 1)), 'input')
            arg0_1 = copy_if_misaligned(arg0_1)
            buf1 = reinterpret_tensor(buf2, (32, 256, 52), (14144, 52, 1), 832)  # alias
            # Topologically Sorted Source Nodes: [values], Original ATen: [aten.index_select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_index_select_1.run(arg2_1, arg0_1, buf1, 425984, stream=raw_stream0)
            del arg0_1
            del arg2_1
            assert_size_stride_grouped((arg4_1, arg3_1), ((12, ), (12, )), ((1, ), (1, )), 'input')
            buf14 = empty_strided_cuda((32, 256, 94), (24064, 94, 1), torch.float32)
            buf13 = reinterpret_tensor(buf14, (32, 256, 12), (24064, 94, 1), 82)  # alias
            # Topologically Sorted Source Nodes: [valid, flip_1, new_ones, flags, index_select_1, arange, positions, getitem_5, getitem_6, add_1, lag_positions, getitem_7, getitem_8, sub_2, getitem_9, difference], Original ATen: [aten.select, aten.slice, aten.flip, aten.new_ones, aten.cat, aten.index_select, aten.arange, aten.add, aten.unsqueeze, aten.sub, aten.index, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_cat_flip_index_index_select_mul_new_ones_select_slice_sub_unsqueeze_2.run(arg4_1, buf1, arg3_1, buf2, arg1_1, buf13, 98304, stream=raw_stream0)
            del arg3_1
            del arg4_1
            del buf0
            assert_size_stride_grouped((arg5_1, arg6_1), ((82, ), (82, )), ((1, ), (1, )), 'input')
            buf3 = empty_strided_cuda((32, 256, 82), (20992, 82, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_3, sub, valid, flip_1, new_ones, flags, getitem_4, change, index_select_2, averages], Original ATen: [aten.slice, aten.sub, aten.select, aten.flip, aten.new_ones, aten.cat, aten.unsqueeze, aten.mul, aten.index_select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_flip_index_select_mul_new_ones_select_slice_sub_unsqueeze_3.run(arg5_1, arg6_1, buf1, buf2, arg1_1, buf3, 671744, stream=raw_stream0)
            del arg6_1
            del buf1
            buf4 = empty_strided_cuda((32, 254, 82), (20832, 82, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_10, getitem_11, beta, getitem_12, mul_3, add_2, averages_1, getitem_14, pow_2, getitem_15, mul_4, add_3], Original ATen: [aten.slice, aten.rsub, aten.mul, aten.add, aten.cat, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_mul_pow_rsub_slice_4.run(buf3, arg5_1, buf4, 666496, stream=raw_stream0)
            buf5 = empty_strided_cuda((32, 256, 82), (20992, 82, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_10, getitem_11, beta, getitem_12, mul_3, add_2, averages_1, getitem_13, averages_2], Original ATen: [aten.slice, aten.rsub, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_mul_rsub_slice_5.run(buf3, arg5_1, buf4, buf5, 671744, stream=raw_stream0)
            del buf4
            buf6 = empty_strided_cuda((32, 248, 82), (20352, 82, 1), torch.float32)
            # Topologically Sorted Source Nodes: [beta, getitem_16, getitem_17, pow_3, getitem_18, mul_5, add_4, averages_3, getitem_20, pow_4, getitem_21, mul_6, add_5], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_mul_pow_rsub_slice_6.run(buf5, arg5_1, buf6, 650752, stream=raw_stream0)
            buf7 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [beta, getitem_16, getitem_17, pow_3, getitem_18, mul_5, add_4, averages_3, getitem_19, averages_4], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_mul_pow_rsub_slice_7.run(buf5, arg5_1, buf6, buf7, 671744, stream=raw_stream0)
            del buf6
            buf8 = empty_strided_cuda((32, 224, 82), (18368, 82, 1), torch.float32)
            # Topologically Sorted Source Nodes: [beta, getitem_22, getitem_23, pow_5, getitem_24, mul_7, add_6, averages_5, getitem_26, pow_6, getitem_27, mul_8, add_7], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_mul_pow_rsub_slice_8.run(buf7, arg5_1, buf8, 587776, stream=raw_stream0)
            buf9 = buf5; del buf5  # reuse
            # Topologically Sorted Source Nodes: [beta, getitem_22, getitem_23, pow_5, getitem_24, mul_7, add_6, averages_5, getitem_25, averages_6], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_mul_pow_rsub_slice_9.run(buf7, arg5_1, buf8, buf9, 671744, stream=raw_stream0)
            del buf7
            del buf8
            buf10 = empty_strided_cuda((32, 128, 82), (10496, 82, 1), torch.float32)
            # Topologically Sorted Source Nodes: [beta, getitem_28, getitem_29, pow_7, getitem_30, mul_9, add_8, averages_7, getitem_32, pow_8, getitem_33, mul_10, add_9], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_mul_pow_rsub_slice_10.run(buf9, arg5_1, buf10, 335872, stream=raw_stream0)
            buf12 = reinterpret_tensor(buf14, (32, 256, 82), (24064, 94, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [beta, getitem_28, getitem_29, pow_7, getitem_30, mul_9, add_8, averages_7, getitem_31, averages_8, getitem_34, arange_1, getitem_35, powers, getitem_36, average, getitem_37, mul_11, averages_9], Original ATen: [aten.rsub, aten.slice, aten.pow, aten.mul, aten.add, aten.cat, aten.unsqueeze, aten.arange, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_cat_mul_pow_rsub_select_slice_unsqueeze_11.run(buf9, arg5_1, buf10, arg1_1, buf12, 671744, stream=raw_stream0)
            del arg5_1
            del buf10
            del buf9
            buf16 = empty_strided_cuda((32, 930), (930, 1), torch.float32)
            # Topologically Sorted Source Nodes: [valid, flip_1, new_ones, flags, getitem_38, flip_2, next_history, getitem_40, getitem_39, next_valid, next_state], Original ATen: [aten.select, aten.slice, aten.flip, aten.new_ones, aten.cat, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_flip_new_ones_select_slice_view_12.run(buf2, buf12, arg1_1, buf16, 29760, stream=raw_stream0)
            del arg1_1
            del buf2
            assert_size_stride(arg7_1, (94, ), (1, ), 'input')
            buf15 = empty_strided_cuda((32, 256, 94), (24064, 94, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result], Original ATen: [aten.index_select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_index_select_13.run(arg7_1, buf14, buf15, 770048, stream=raw_stream0)
            del arg7_1
            del buf12
            del buf13
            del buf14
        return (buf15, reinterpret_tensor(buf16, (32, 1, 1, 930), (930, 930, 930, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((32, 256, 112), (28672, 112, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((32, 1, 1, 930), (930, 930, 930, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg4_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg5_1 = rand_strided((82, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((82, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg7_1 = rand_strided((94, ), (1, ), device='cuda:0', dtype=torch.int64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
