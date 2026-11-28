rms_rows_kernel:                        ; @rms_rows_kernel
; %bb.0:                                ; %entry
	ldu_b64 s2, s0, 0x10
	smul_i32 s4, 0xb00, s4
	and_b32 r0, 0x3ff, r0
	add_u32 r12, s4, r0
	mov_b32 r13, 0
	shl_b64 r2, 1, r12
	ldu_b128 s8, s0, 0x0
	arrive slcnt(0)
	mov_b32 r1, s3
	add_co_u32 r10, s2, r2
	addc_co_u32 r11, r1, r3
	add_co_u32 r14, 0x1000, r10
	addc_co_u32 r15, r11, 0
	ldg_u16 r2, r10, 0x0
	ldg_u16 r3, r10, 0x200
	ldg_u16 r4, r10, 0x400
	ldg_u16 r5, r10, 0x600
	ldg_u16 r6, r10, 0x800
	ldg_u16 r7, r10, 0xa00
	add_co_u32 r16, 0x1200, r10
	ldg_u16 r8, r10, 0xc00
	addc_co_u32 r17, r11, 0
	ldg_u16 r9, r10, 0xe00
	add_co_u32 r18, 0x1400, r10
	ldg_u16 r10, r14, 0x0
	addc_co_u32 r19, r11, 0
	ldg_u16 r11, r16, 0x0
	smov_b32 s3, 0
	ldg_u16 r12, r18, 0x0
	arrive gvmcnt(10)
	shl_b32 r2, 16, r2
	arrive gvmcnt(9)
	shl_b32 r3, 16, r3
	mul_f32 r3, r3, r3
	fmac_f32 r3, r2, r2
	arrive gvmcnt(8)
	shl_b32 r4, 16, r4
	fmac_f32 r3, r4, r4
	arrive gvmcnt(7)
	shl_b32 r5, 16, r5
	fmac_f32 r3, r5, r5
	arrive gvmcnt(6)
	shl_b32 r6, 16, r6
	fmac_f32 r3, r6, r6
	arrive gvmcnt(5)
	shl_b32 r7, 16, r7
	fmac_f32 r3, r7, r7
	arrive gvmcnt(4)
	shl_b32 r8, 16, r8
	fmac_f32 r3, r8, r8
	arrive gvmcnt(3)
	shl_b32 r9, 16, r9
	fmac_f32 r3, r9, r9
	arrive gvmcnt(2)
	shl_b32 r10, 16, r10
	fmac_f32 r3, r10, r10
	arrive gvmcnt(1)
	shl_b32 r2, 16, r11
	fmac_f32 r3, r2, r2
	arrive gvmcnt(0)
	shl_b32 r4, 16, r12
	fmac_f32 r3, r4, r4
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	shl_add_u32 r2, 2, r0, 0
	snop 1
	sts_b32 r2, 0x0, r3
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	xor_b32 r4, 0x80, r0
	shl_add_u32 r4, 2, r4, 0
	snop 1
	lds_b32 r4, r4, 0x0
	arrive bsmcnt(0)
	add_f32 r3, r3, r4
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	sts_b32 r2, 0x0, r3
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	xor_b32 r4, r0, 64
	shl_add_u32 r4, 2, r4, 0
	snop 1
	lds_b32 r4, r4, 0x0
	arrive bsmcnt(0)
	add_f32 r3, r3, r4
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	sts_b32 r2, 0x0, r3
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	xor_b32 r2, r0, 32
	mbcnt_lo_b32 r4, -1, 0
	shl_add_u32 r2, 2, r2, 0
	mbcnt_hi_b32 r4, -1, r4
	xor_b32 r5, r4, 16
	lds_b32 r2, r2, 0x0
	cmp_lt_i32 s0, r5, 64
	shl_b32 r26, 1, r0
	or_b32 r17, 0x400, r0
	mov_b32 r18, s3
	mov_b32 r27, 0x58800000
	arrive bsmcnt(0)
	add_f32 r2, r3, r2
	csel_b32 r3, r5, r4, s0
	shl_b32 r3, 2, r3
	smov_b32 s0, 0x45300000
	mov_b32 r4, 0x3f800000
	sm_bperm_b32 r3, r3, 0x0, r2
	arrive bsmcnt(0)
	add_f32 r2, r2, r3
	snop 1
	add_f32 r2, r2, r2 row_ror:8 rmsk:15 bmsk:15 bc:0
	mov_b32 r3, r2
	snop 0
	mov_b32 r3, r2 row_shl:4 rmsk:15 bmsk:5 bc:0
	mov_b32 r3, r2 row_shr:4 rmsk:15 bmsk:10 bc:0
	add_f32 r2, r2, r3
	snop 1
	add_f32 r2, r2, r2 quad_perm:[2,3,0,1] rmsk:15 bmsk:15 bc:0
	snop 1
	add_f32 r2, r2, r2 quad_perm:[1,0,3,2] rmsk:15 bmsk:15 bc:0
	div_scale_f32 r3, s0, s0, r2
	rcp_f32 r5, r3
	div_scale_f32 r6, r2, s0, r2
	fma_f32 r7, neg(r3), r5, r4
	fmac_f32 r5, r7, r5
	mul_f32 r7, r6, r5
	fma_f32 r8, neg(r3), r7, r6
	fmac_f32 r7, r8, r5
	fmac_f32 r6, neg(r3), r7
	div_fmas_f32 r3, r6, r5, r7
	div_fixup_f32 r2, r3, s0, r2
	add_f32 r5, 0x358637bd, r2
	add_co_u32 r2, s4, r0
	mov_b32 r3, r13
	addc_co_u32 r3, 0, r3
	shl_b64 r10, 1, r2
	add_co_u32 r28, s2, r10
	addc_co_u32 r29, r1, r11
	add_co_u32 r6, s10, r26
	mov_b32 r2, s11
	addc_co_u32 r7, r2, r13
	ldg_u16 r8, r28, 0x0
	add_co_u32 r2, s8, r10
	mov_b32 r10, s9
	addc_co_u32 r3, r10, r11
	ldg_u16 r9, s10, r26, 0x0
	ldg_u16 r11, r28, 0x200
	ldg_u16 r12, s10, r26, 0x200
	ldg_u16 r13, r28, 0x400
	ldg_u16 r14, s10, r26, 0x400
	ldg_u16 r15, r28, 0x600
	ldg_u16 r16, s10, r26, 0x600
	add_co_u32 r20, r17, s4
	addc_co_u32 r21, 0, r18
	shl_b64 r30, 1, r20
	add_co_u32 r20, s2, r30
	addc_co_u32 r21, r1, r31
	shl_b32 r17, 1, r17
	add_co_u32 r30, s8, r30
	ldg_u16 r19, r20, 0x0
	ldg_u16 r17, s10, r17, 0x0
	ldg_u16 r20, r28, 0xa00
	ldg_u16 r21, s10, r26, 0xa00
	ldg_u16 r22, r28, 0xc00
	ldg_u16 r24, s10, r26, 0xc00
	or_b32 r0, 0x800, r0
	addc_co_u32 r31, r10, r31
	add_co_u32 r32, r0, s4
	addc_co_u32 r33, 0, r18
	ldg_u16 r25, r28, 0xe00
	ldg_u16 r26, s10, r26, 0xe00
	shl_b64 r32, 1, r32
	shl_b32 r23, 1, r0
	add_co_u32 r0, s2, r32
	addc_co_u32 r1, r1, r33
	add_co_u32 r32, s8, r32
	addc_co_u32 r33, r10, r33
	ldg_u16 r0, r0, 0x0
	ldg_u16 r1, s10, r23, 0x0
	add_co_u32 r34, 0x1200, r28
	addc_co_u32 r35, r29, 0
	cmp_gt_f32 s0, 0xd800000, r5
	snop 0
	ldg_u16 r10, r34, 0x0
	add_co_u32 r34, 0x1200, r6
	addc_co_u32 r35, r7, 0
	snop 1
	ldg_u16 r18, r34, 0x0
	add_co_u32 r34, 0x1200, r2
	addc_co_u32 r35, r3, 0
	add_co_u32 r28, 0x1400, r28
	addc_co_u32 r29, r29, 0
	add_co_u32 r6, 0x1400, r6
	addc_co_u32 r7, r7, 0
	ldg_u16 r23, r28, 0x0
	mov_b32 r28, 0x7fff0000
	ldg_u16 r6, r6, 0x0
	mov_b32 r7, 0x71800000
	csel_b32 r7, r7, r4, s0
	mul_f32 r5, r5, r7
	csel_b32 r4, r27, r4, s0
	rsq_f32 r5, r5
	snop 0
	mul_f32 r4, r4, r5
	arrive gvmcnt(21)
	shl_b32 r5, 16, r8
	mul_f32 r5, r4, r5
	arrive gvmcnt(20)
	shl_b32 r7, 16, r9
	mul_f32 r5, r5, r7
	cmp_u_f32 s0, r5, r5
	arrive gvmcnt(19)
	shl_b32 r8, 16, r11
	mul_f32 r8, r4, r8
	arrive gvmcnt(18)
	shl_b32 r9, 16, r12
	mul_f32 r7, r8, r9
	cmp_u_f32 s2, r7, r7
	csel_b32 r5, r28, r5, s0
	arrive gvmcnt(17)
	shl_b32 r11, 16, r13
	mul_f32 r11, r4, r11
	arrive gvmcnt(16)
	shl_b32 r12, 16, r14
	mul_f32 r8, r11, r12
	cmp_u_f32 s4, r8, r8
	bfe_u32 r11, r5, 16, 1
	csel_b32 r7, r28, r7, s2
	bfe_u32 r12, r7, 16, 1
	add_u32 r5, r5, r11
	csel_b32 r8, r28, r8, s4
	add_u32 r7, r7, r12
	add_u32 r5, 0x7fff, r5
	add_u32 r7, 0x7fff, r7
	shr_b32 r5, 16, r5
	shr_b32 r7, 16, r7
	arrive gvmcnt(15)
	shl_b32 r13, 16, r15
	mul_f32 r13, r4, r13
	stg_b16 r2, 0x0, r5 devc
	stg_b16 r2, 0x200, r7 devc
	arrive gvmcnt(16)
	shl_b32 r14, 16, r16
	mul_f32 r9, r13, r14
	cmp_u_f32 s6, r9, r9
	bfe_u32 r13, r8, 16, 1
	add_u32 r8, r8, r13
	add_u32 r8, 0x7fff, r8
	shr_b32 r8, 16, r8
	csel_b32 r9, r28, r9, s6
	bfe_u32 r14, r9, 16, 1
	add_u32 r9, r9, r14
	add_u32 r9, 0x7fff, r9
	shr_b32 r9, 16, r9
	stg_b16 r2, 0x400, r8 devc
	arrive gvmcnt(16)
	shl_b32 r11, 16, r19
	mul_f32 r11, r4, r11
	stg_b16 r2, 0x600, r9 devc
	arrive gvmcnt(16)
	shl_b32 r12, 16, r17
	mul_f32 r11, r11, r12
	cmp_u_f32 s0, r11, r11
	arrive gvmcnt(15)
	shl_b32 r13, 16, r20
	mul_f32 r13, r4, r13
	arrive gvmcnt(14)
	shl_b32 r14, 16, r21
	mul_f32 r12, r13, r14
	cmp_u_f32 s2, r12, r12
	csel_b32 r5, r28, r11, s0
	bfe_u32 r8, r5, 16, 1
	add_u32 r5, r5, r8
	add_u32 r5, 0x7fff, r5
	csel_b32 r7, r28, r12, s2
	bfe_u32 r9, r7, 16, 1
	add_u32 r7, r7, r9
	shr_b32 r5, 16, r5
	add_u32 r7, 0x7fff, r7
	arrive gvmcnt(13)
	shl_b32 r15, 16, r22
	mul_f32 r15, r4, r15
	stg_b16 r30, 0x0, r5 devc
	shr_b32 r5, 16, r7
	arrive gvmcnt(13)
	shl_b32 r16, 16, r24
	mul_f32 r13, r15, r16
	cmp_u_f32 s4, r13, r13
	stg_b16 r2, 0xa00, r5 devc
	snop 2
	csel_b32 r5, r28, r13, s4
	bfe_u32 r7, r5, 16, 1
	add_u32 r5, r5, r7
	add_u32 r5, 0x7fff, r5
	shr_b32 r5, 16, r5
	arrive gvmcnt(13)
	shl_b32 r7, 16, r25
	mul_f32 r7, r4, r7
	stg_b16 r2, 0xc00, r5 devc
	arrive gvmcnt(13)
	shl_b32 r8, 16, r26
	mul_f32 r7, r7, r8
	cmp_u_f32 s0, r7, r7
	arrive gvmcnt(12)
	shl_b32 r0, 16, r0
	mul_f32 r0, r4, r0
	arrive gvmcnt(11)
	shl_b32 r1, 16, r1
	mul_f32 r0, r0, r1
	csel_b32 r5, r28, r7, s0
	cmp_u_f32 s0, r0, r0
	bfe_u32 r7, r5, 16, 1
	add_u32 r5, r5, r7
	add_u32 r1, 0x7fff, r5
	shr_b32 r1, 16, r1
	csel_b32 r0, r28, r0, s0
	snop 0
	stg_b16 r2, 0xe00, r1 devc
	bfe_u32 r1, r0, 16, 1
	add_u32 r0, r0, r1
	add_u32 r0, 0x7fff, r0
	shr_b32 r0, 16, r0
	add_co_u32 r2, 0x1400, r2
	addc_co_u32 r3, r3, 0
	stg_b16 r32, 0x0, r0 devc
	arrive gvmcnt(12)
	shl_b32 r1, 16, r10
	mul_f32 r1, r4, r1
	arrive gvmcnt(11)
	shl_b32 r5, 16, r18
	mul_f32 r1, r1, r5
	cmp_u_f32 s0, r1, r1
	snop 3
	csel_b32 r0, r28, r1, s0
	bfe_u32 r1, r0, 16, 1
	add_u32 r0, r0, r1
	add_u32 r0, 0x7fff, r0
	shr_b32 r0, 16, r0
	arrive gvmcnt(10)
	shl_b32 r1, 16, r23
	mul_f32 r1, r4, r1
	stg_b16 r34, 0x0, r0 devc
	arrive gvmcnt(10)
	shl_b32 r4, 16, r6
	mul_f32 r1, r1, r4
	cmp_u_f32 s0, r1, r1
	snop 3
	csel_b32 r0, r28, r1, s0
	bfe_u32 r1, r0, 16, 1
	add_u32 r0, r0, r1
	add_u32 r0, 0x7fff, r0
	shr_b32 r0, 16, r0
	snop 1
	stg_b16 r2, 0x0, r0 devc
	snop 2
	endk
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.macahca_kernel rms_rows_kernel
		.macahca_mtreg_size 5
		.macahca_streg_size 1
		.macahca_priority 0
		.macahca_float_mode 240
		.macahca_privilege 0
		.macahca_debug_mode 0
		.macahca_ieee_mode 1
		.macahca_bulky_mode 0
		.macahca_fp16_overflow_mode 0
		.macahca_perf_on 0
		.macahca_priv_segm_on 0
		.macahca_user_streg_count 4
		.macahca_user_trap_handler_on 0
		.macahca_streg_block_id_x_on 1
		.macahca_streg_block_id_y_on 0
		.macahca_streg_block_id_z_on 0
		.macahca_streg_block_info_on 0
		.macahca_enable_mtreg_thread_id 0
		.macahca_exception_address_watch_on 0
		.macahca_exception_memory_violation_on 0
		.macahca_bsm_size 0
		.macahca_exception_on 0
		.macahca_streg_kernarg_segm_ptr_on 1
		.macahca_streg_dispatch_ptr_on 0
		.macahca_streg_prvt_init_on 0
		.macahca_streg_prvt_segm_size_on 0
		.macahca_unorder_dispatch_on 0
		.macahca_warps_per_dpc 416
		.macahca_blocks_per_ap 16
	.end_macahca_kernel
	.text
	.fill 4, 8, 0x2320
	.p2align 8
.Lfunc_end2:
	.size	rms_rows_kernel, .Lfunc_end2-rms_rows_kernel
                                        