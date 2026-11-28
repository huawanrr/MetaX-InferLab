rms_rows_kernel:                        ; @rms_rows_kernel
; %bb.0:                                ; %entry
	ldu_b64 s6, s0, 0x10
	and_b32 r3, 0x3ff, r0
	smul_i32 s4, 0xb00, s4
	shl_b32 r6, 1, r3
	add_u32 r0, r6, s4
	mov_b32 r1, 0
	shl_b64 r4, 1, r0
	arrive slcnt(0)
	add_co_u32 r12, s6, r4
	mov_b32 r7, s7
	addc_co_u32 r13, r7, r5
	add_co_u32 r14, 0x1000, r12
	addc_co_u32 r15, r13, 0
	ldg_b32 r9, r12, 0xa00
	add_co_u32 r16, 0x1200, r12
	ldg_b32 r10, r12, 0xc00
	ldg_b32 r11, r12, 0xe00
	ldg_b32 r0, r12, 0x0
	ldg_b32 r2, r12, 0x200
	addc_co_u32 r17, r13, 0
	add_co_u32 r18, 0x1400, r12
	ldg_b32 r5, r12, 0x600
	ldg_b32 r4, r12, 0x400
	ldg_b32 r8, r12, 0x800
	ldg_b32 r12, r14, 0x0
	addc_co_u32 r19, r13, 0
	ldg_b32 r13, r16, 0x0
	ldu_b128 s8, s0, 0x0
	ldg_b32 r14, r18, 0x0
	smov_b32 s3, 0
	smov_b32 s2, 0xffff0000
	arrive gvmcnt(10)
	and_b32 r20, 0xffff0000, r9
	arrive gvmcnt(9)
	and_b32 r21, 0xffff0000, r10
	arrive gvmcnt(8)
	and_b32 r22, 0xffff0000, r11
	arrive gvmcnt(7)
	and_b32 r15, 0xffff0000, r0
	arrive gvmcnt(6)
	and_b32 r16, 0xffff0000, r2
	shl_b32 r2, 16, r2
	mul_f32 r23, r2, r2
	shl_b32 r0, 16, r0
	fmac_f32 r23, r0, r0
	arrive gvmcnt(2)
	and_b32 r2, 0xffff0000, r12
	and_b32 r17, 0xffff0000, r4
	shl_b32 r4, 16, r4
	fmac_f32 r23, r4, r4
	arrive gvmcnt(1)
	and_b32 r0, 0xffff0000, r13
	and_b32 r18, 0xffff0000, r5
	shl_b32 r5, 16, r5
	fmac_f32 r23, r5, r5
	and_b32 r19, 0xffff0000, r8
	shl_b32 r8, 16, r8
	fmac_f32 r23, r8, r8
	shl_b32 r9, 16, r9
	fmac_f32 r23, r9, r9
	shl_b32 r10, 16, r10
	fmac_f32 r23, r10, r10
	shl_b32 r11, 16, r11
	fmac_f32 r23, r11, r11
	shl_b32 r12, 16, r12
	fmac_f32 r23, r12, r12
	shl_b32 r4, 16, r13
	fmac_f32 r23, r4, r4
	arrive gvmcnt(0)
	shl_b32 r8, 16, r14
	fmac_f32 r23, r8, r8
	fmac_f32 r23, r15, r15
	fmac_f32 r23, r16, r16
	fmac_f32 r23, r17, r17
	fmac_f32 r23, r18, r18
	fmac_f32 r23, r19, r19
	fmac_f32 r23, r20, r20
	fmac_f32 r23, r21, r21
	fmac_f32 r23, r22, r22
	fmac_f32 r23, r2, r2
	fmac_f32 r23, r0, r0
	and_b32 r5, 0xffff0000, r14
	fmac_f32 r23, r5, r5
	arrive bsmcnt(0) & slcnt(0)
	barrier
	arrive bsmcnt(0)
	shl_b32 r2, 2, r3
	add_u32 r0, 0, r2
	snop 1
	sts_b32 r0, 0x0, r23
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	xor_b32 r4, r3, 64
	shl_add_u32 r4, 2, r4, 0
	snop 1
	lds_b32 r4, r4, 0x0
	arrive bsmcnt(0)
	add_f32 r4, r4, r23
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	sts_b32 r0, 0x0, r4
	arrive bsmcnt(0)
	barrier
	arrive bsmcnt(0)
	xor_b32 r0, r3, 32
	mbcnt_lo_b32 r3, -1, 0
	mbcnt_hi_b32 r3, -1, r3
	shl_add_u32 r0, 2, r0, 0
	xor_b32 r5, r3, 16
	cmp_lt_i32 s0, r5, 64
	lds_b32 r0, r0, 0x0
	mov_b32 r8, 0x3f800000
	mov_b32 r11, s3
	ldg_b32 r18, s10, r2, 0x200
	csel_b32 r3, r5, r3, s0
	shl_b32 r3, 2, r3
	arrive bsmcnt(0)
	add_f32 r0, r4, r0
	smov_b32 s0, 0x45300000
	ldg_b32 r23, s10, r2, 0x600
	sm_bperm_b32 r3, r3, 0x0, r0
	arrive bsmcnt(0)
	add_f32 r0, r0, r3
	mov_b32 r13, s11
	mov_b32 r16, s9
	add_f32 r0, r0, r0 row_ror:8 rmsk:15 bmsk:15 bc:0
	mov_b32 r3, r0
	snop 0
	mov_b32 r3, r0 row_shl:4 rmsk:15 bmsk:5 bc:0
	mov_b32 r3, r0 row_shr:4 rmsk:15 bmsk:10 bc:0
	add_f32 r0, r0, r3
	snop 1
	add_f32 r0, r0, r0 quad_perm:[2,3,0,1] rmsk:15 bmsk:15 bc:0
	snop 1
	add_f32 r0, r0, r0 quad_perm:[1,0,3,2] rmsk:15 bmsk:15 bc:0
	div_scale_f32 r3, s0, s0, r0
	rcp_f32 r4, r3
	div_scale_f32 r5, r0, s0, r0
	fma_f32 r9, neg(r3), r4, r8
	fmac_f32 r4, r9, r4
	mul_f32 r9, r5, r4
	fma_f32 r10, neg(r3), r9, r5
	fmac_f32 r9, r10, r4
	fmac_f32 r5, neg(r3), r9
	div_fmas_f32 r3, r5, r4, r9
	add_co_u32 r4, r6, s4
	addc_co_u32 r5, 0, r11
	shl_b64 r32, 1, r4
	add_co_u32 r4, s6, r32
	addc_co_u32 r5, r7, r33
	div_fixup_f32 r0, r3, s0, r0
	add_f32 r3, 0x358637bd, r0
	ldg_b32 r14, r4, 0x0
	ldg_b32 r17, r4, 0x200
	ldg_b32 r15, s10, r2, 0x0
	ldg_b32 r19, r4, 0x400
	ldg_b32 r21, r4, 0x600
	ldg_b32 r20, s10, r2, 0x400
	ldg_b32 r24, r4, 0x800
	ldg_b32 r25, s10, r2, 0x800
	ldg_b32 r26, r4, 0xa00
	ldg_b32 r27, s10, r2, 0xa00
	ldg_b32 r28, r4, 0xc00
	ldg_b32 r29, s10, r2, 0xc00
	ldg_b32 r30, r4, 0xe00
	ldg_b32 r31, s10, r2, 0xe00
	cmp_gt_f32 s0, 0xd800000, r3
	add_co_u32 r12, s10, r2
	addc_co_u32 r1, r13, r1
	mov_b32 r9, 0x71800000
	add_co_u32 r2, s8, r32
	csel_b32 r9, r9, r8, s0
	mul_f32 r9, r3, r9
	or_b32 r6, 0x800, r6
	mov_b32 r10, 0x58800000
	addc_co_u32 r3, r16, r33
	csel_b32 r8, r10, r8, s0
	add_co_u32 r10, r6, s4
	addc_co_u32 r11, 0, r11
	rsq_f32 r9, r9
	shl_b64 r10, 1, r10
	shl_b32 r22, 1, r6
	mul_f32 r6, r8, r9
	add_co_u32 r8, s6, r10
	addc_co_u32 r9, r7, r11
	add_co_u32 r34, s8, r10
	addc_co_u32 r35, r16, r11
	ldg_b32 r7, r8, 0x0
	ldg_b32 r8, s10, r22, 0x0
	add_co_u32 r10, 0x1200, r4
	addc_co_u32 r11, r5, 0
	mov_b32 r0, 0x7fff0000
	snop 0
	ldg_b32 r9, r10, 0x0
	add_co_u32 r10, 0x1200, r12
	addc_co_u32 r11, r1, 0
	add_co_u32 r36, 0x1200, r2
	addc_co_u32 r37, r3, 0
	ldg_b32 r10, r10, 0x0
	add_co_u32 r4, 0x1400, r4
	addc_co_u32 r5, r5, 0
	add_co_u32 r12, 0x1400, r12
	addc_co_u32 r13, r1, 0
	ldg_b32 r4, r4, 0x0
	snop 0
	ldg_b32 r1, r12, 0x0
	arrive gvmcnt(19)
	shl_b32 r11, 16, r14
	mul_f32 r11, r6, r11
	arrive gvmcnt(17)
	shl_b32 r13, 16, r15
	mul_f32 r11, r11, r13
	cmp_u_f32 s0, r11, r11
	and_b32 r16, 0xffff0000, r18
	and_b32 r33, 0xffff0000, r23
	and_b32 r5, 0xffff0000, r14
	mul_f32 r5, r6, r5
	csel_b32 r11, r0, r11, s0
	and_b32 r14, 0xffff0000, r17
	mul_f32 r14, r6, r14
	mul_f32 r13, r14, r16
	cmp_u_f32 s8, r13, r13
	and_b32 r12, 0xffff0000, r15
	mul_f32 r5, r5, r12
	cmp_u_f32 s4, r5, r5
	shl_b32 r15, 16, r17
	mul_f32 r15, r6, r15
	csel_b32 r13, r0, r13, s8
	shl_b32 r17, 16, r18
	mul_f32 r12, r15, r17
	cmp_u_f32 s6, r12, r12
	csel_b32 r5, r0, r5, s4
	arrive gvmcnt(16)
	and_b32 r18, 0xffff0000, r19
	mul_f32 r18, r6, r18
	shl_b32 r19, 16, r19
	mul_f32 r19, r6, r19
	csel_b32 r12, r0, r12, s6
	arrive gvmcnt(15)
	and_b32 r32, 0xffff0000, r21
	mul_f32 r32, r6, r32
	mul_f32 r17, r32, r33
	cmp_u_f32 s0, r17, r17
	arrive gvmcnt(14)
	and_b32 r22, 0xffff0000, r20
	mul_f32 r15, r18, r22
	cmp_u_f32 s12, r15, r15
	bfe_u32 r18, r11, 16, 1
	add_u32 r11, r11, r18
	add_u32 r11, 0x7fff, r11
	shr_b32 r11, 16, r11
	shl_b32 r23, 16, r23
	csel_b32 r15, r0, r15, s12
	shl_b32 r20, 16, r20
	mul_f32 r14, r19, r20
	cmp_u_f32 s10, r14, r14
	bfe_u32 r19, r5, 16, 1
	bfe_u32 r20, r12, 16, 1
	add_u32 r5, r5, r19
	add_u32 r12, r12, r20
	csel_b32 r14, r0, r14, s10
	bfe_u32 r22, r14, 16, 1
	add_u32 r5, 0x7fff, r5
	add_u32 r12, 0x7fff, r12
	add_u32 r14, r14, r22
	and_or_b32 r5, r5, s2, r11
	shr_b32 r12, 16, r12
	add_u32 r14, 0x7fff, r14
	stg_b32 r2, 0x0, r5 devc
	shr_b32 r14, 16, r14
	shl_b32 r21, 16, r21
	mul_f32 r21, r6, r21
	mul_f32 r16, r21, r23
	cmp_u_f32 s14, r16, r16
	bfe_u32 r21, r13, 16, 1
	add_u32 r13, r13, r21
	bfe_u32 r23, r15, 16, 1
	add_u32 r13, 0x7fff, r13
	add_u32 r15, r15, r23
	and_or_b32 r11, r13, s2, r12
	csel_b32 r5, r0, r16, s14
	add_u32 r15, 0x7fff, r15
	stg_b32 r2, 0x200, r11 devc
	bfe_u32 r11, r5, 16, 1
	add_u32 r5, r5, r11
	and_or_b32 r12, r15, s2, r14
	csel_b32 r11, r0, r17, s0
	add_u32 r5, 0x7fff, r5
	stg_b32 r2, 0x400, r12 devc
	bfe_u32 r12, r11, 16, 1
	add_u32 r11, r11, r12
	shr_b32 r5, 16, r5
	add_u32 r11, 0x7fff, r11
	and_or_b32 r5, r11, s2, r5
	arrive gvmcnt(16)
	shl_b32 r11, 16, r24
	mul_f32 r11, r6, r11
	stg_b32 r2, 0x600, r5 devc
	and_b32 r5, 0xffff0000, r24
	arrive gvmcnt(16)
	shl_b32 r12, 16, r25
	mul_f32 r11, r11, r12
	cmp_u_f32 s0, r11, r11
	mul_f32 r5, r6, r5
	and_b32 r12, 0xffff0000, r25
	mul_f32 r5, r5, r12
	snop 0
	csel_b32 r11, r0, r11, s0
	cmp_u_f32 s0, r5, r5
	bfe_u32 r12, r11, 16, 1
	add_u32 r11, r11, r12
	add_u32 r11, 0x7fff, r11
	shr_b32 r11, 16, r11
	csel_b32 r5, r0, r5, s0
	bfe_u32 r12, r5, 16, 1
	add_u32 r5, r5, r12
	add_u32 r5, 0x7fff, r5
	and_or_b32 r5, r5, s2, r11
	arrive gvmcnt(15)
	shl_b32 r11, 16, r26
	mul_f32 r11, r6, r11
	stg_b32 r2, 0x800, r5 devc
	and_b32 r5, 0xffff0000, r26
	arrive gvmcnt(15)
	shl_b32 r12, 16, r27
	mul_f32 r11, r11, r12
	cmp_u_f32 s0, r11, r11
	mul_f32 r5, r6, r5
	and_b32 r12, 0xffff0000, r27
	mul_f32 r5, r5, r12
	snop 0
	csel_b32 r11, r0, r11, s0
	cmp_u_f32 s0, r5, r5
	bfe_u32 r12, r11, 16, 1
	add_u32 r11, r11, r12
	add_u32 r11, 0x7fff, r11
	shr_b32 r11, 16, r11
	csel_b32 r5, r0, r5, s0
	bfe_u32 r12, r5, 16, 1
	add_u32 r5, r5, r12
	add_u32 r5, 0x7fff, r5
	and_or_b32 r5, r5, s2, r11
	arrive gvmcnt(14)
	shl_b32 r11, 16, r28
	mul_f32 r11, r6, r11
	stg_b32 r2, 0xa00, r5 devc
	and_b32 r5, 0xffff0000, r28
	arrive gvmcnt(14)
	shl_b32 r12, 16, r29
	mul_f32 r11, r11, r12
	cmp_u_f32 s0, r11, r11
	mul_f32 r5, r6, r5
	and_b32 r12, 0xffff0000, r29
	mul_f32 r5, r5, r12
	snop 0
	csel_b32 r11, r0, r11, s0
	cmp_u_f32 s0, r5, r5
	bfe_u32 r12, r11, 16, 1
	add_u32 r11, r11, r12
	add_u32 r11, 0x7fff, r11
	shr_b32 r11, 16, r11
	csel_b32 r5, r0, r5, s0
	bfe_u32 r12, r5, 16, 1
	add_u32 r5, r5, r12
	add_u32 r5, 0x7fff, r5
	and_or_b32 r5, r5, s2, r11
	arrive gvmcnt(13)
	shl_b32 r11, 16, r30
	mul_f32 r11, r6, r11
	stg_b32 r2, 0xc00, r5 devc
	and_b32 r5, 0xffff0000, r30
	arrive gvmcnt(13)
	shl_b32 r12, 16, r31
	mul_f32 r11, r11, r12
	cmp_u_f32 s0, r11, r11
	mul_f32 r5, r6, r5
	and_b32 r12, 0xffff0000, r31
	mul_f32 r5, r5, r12
	snop 0
	csel_b32 r11, r0, r11, s0
	cmp_u_f32 s0, r5, r5
	bfe_u32 r12, r11, 16, 1
	add_u32 r11, r11, r12
	add_u32 r11, 0x7fff, r11
	shr_b32 r11, 16, r11
	csel_b32 r5, r0, r5, s0
	bfe_u32 r12, r5, 16, 1
	add_u32 r5, r5, r12
	add_u32 r5, 0x7fff, r5
	and_or_b32 r5, r5, s2, r11
	snop 1
	stg_b32 r2, 0xe00, r5 devc
	arrive gvmcnt(13)
	and_b32 r5, 0xffff0000, r7
	shl_b32 r7, 16, r7
	arrive gvmcnt(12)
	shl_b32 r11, 16, r8
	mul_f32 r7, r6, r7
	mul_f32 r7, r7, r11
	cmp_u_f32 s0, r7, r7
	mul_f32 r5, r6, r5
	and_b32 r8, 0xffff0000, r8
	mul_f32 r5, r5, r8
	add_co_u32 r2, 0x1400, r2
	csel_b32 r7, r0, r7, s0
	cmp_u_f32 s0, r5, r5
	bfe_u32 r8, r7, 16, 1
	add_u32 r7, r7, r8
	add_u32 r7, 0x7fff, r7
	shr_b32 r7, 16, r7
	csel_b32 r5, r0, r5, s0
	bfe_u32 r8, r5, 16, 1
	add_u32 r5, r5, r8
	add_u32 r5, 0x7fff, r5
	and_or_b32 r5, r5, s2, r7
	arrive gvmcnt(11)
	shl_b32 r7, 16, r9
	mul_f32 r7, r6, r7
	stg_b32 r34, 0x0, r5 devc
	and_b32 r5, 0xffff0000, r9
	arrive gvmcnt(11)
	shl_b32 r8, 16, r10
	mul_f32 r7, r7, r8
	cmp_u_f32 s0, r7, r7
	mul_f32 r5, r6, r5
	and_b32 r8, 0xffff0000, r10
	mul_f32 r5, r5, r8
	addc_co_u32 r3, r3, 0
	csel_b32 r7, r0, r7, s0
	cmp_u_f32 s0, r5, r5
	bfe_u32 r8, r7, 16, 1
	add_u32 r7, r7, r8
	add_u32 r7, 0x7fff, r7
	shr_b32 r7, 16, r7
	csel_b32 r5, r0, r5, s0
	bfe_u32 r8, r5, 16, 1
	add_u32 r5, r5, r8
	add_u32 r5, 0x7fff, r5
	and_or_b32 r5, r5, s2, r7
	snop 1
	stg_b32 r36, 0x0, r5 devc
	arrive gvmcnt(11)
	and_b32 r5, 0xffff0000, r4
	shl_b32 r4, 16, r4
	arrive gvmcnt(10)
	shl_b32 r7, 16, r1
	mul_f32 r4, r6, r4
	mul_f32 r4, r4, r7
	cmp_u_f32 s0, r4, r4
	mul_f32 r5, r6, r5
	and_b32 r1, 0xffff0000, r1
	mul_f32 r1, r5, r1
	snop 0
	csel_b32 r4, r0, r4, s0
	cmp_u_f32 s0, r1, r1
	bfe_u32 r5, r4, 16, 1
	add_u32 r4, r4, r5
	add_u32 r4, 0x7fff, r4
	shr_b32 r4, 16, r4
	csel_b32 r0, r0, r1, s0
	bfe_u32 r1, r0, 16, 1
	add_u32 r0, r0, r1
	add_u32 r0, 0x7fff, r0
	and_or_b32 r0, r0, s2, r4
	snop 1
	stg_b32 r2, 0x0, r0 devc
	snop 2
	endk
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.macahca_kernel rms_rows_kernel
		.macahca_mtreg_size 5
		.macahca_streg_size 2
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
                                        