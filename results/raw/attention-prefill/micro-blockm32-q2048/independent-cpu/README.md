# 固定 2,048 个 query token 的分派核验

同一份 CPU 输入依次经过兼容基线、`blockm32` 和 `blockm32_q2048` 三个真实 Python wrapper。检查器为张量提供形状、步幅和对象身份，在 Triton launch 边界逐项比较内核名、grid、全部参数与调用次数。三份生成模块中的 `kernel_unified_attention` 函数 AST 相同。设备编译、数值和耗时由 GPU 微基准单独验证。[38 组原始记录](cpu-wrapper-dispatch.json) · [源码与记录的 SHA256](sha256.json)

宽守卫在 16 组中生效，窄守卫在 7 组中生效。单请求 Q=2,048、KV 长度分别为 2,048、8,192、32,768 时，窄候选与宽候选传给 launch 的所有参数相同。Q=17、2,047、2,049 与两条各 1,024 的请求都使用兼容基线的参数。Q=2,048 的滑窗、16-token 页及量化输入也保留基线分派。

守卫读批内最大的单请求 query 长度。四个包含 Q=2,048 的混排样例都命中窄守卫，覆盖了 wrapper 的一般行为。这些批次的 query token 总数大于本轮服务的单步预算 2,048。

在仓库根目录、拥有相同安装版源码的环境中，可以在 CPU 上复核。

```bash
out=$(mktemp -d)
audit=results/raw/attention-prefill/micro-blockm32-q2048/independent-cpu
python3 kernels/attention_prefill/prepare.py --candidate blockm32 --output "$out/broad"
python3 kernels/attention_prefill/prepare.py --candidate blockm32_q2048 --output "$out/narrow"
python3 "$audit/compare_wrappers.py" "$out/narrow" "$out/broad" "$out/dispatch.json"
python3 -c 'import json,sys; assert json.load(open(sys.argv[1])) == json.load(open(sys.argv[2]))' "$audit/cpu-wrapper-dispatch.json" "$out/dispatch.json"
```

生成器也接受 `--stock` 指向相同 SHA256 的离线源码。[生成器](../../../../../kernels/attention_prefill/prepare.py) · [独立比较器](compare_wrappers.py) · [CPU 张量和回退样例](kv-blockm-independent.py)
