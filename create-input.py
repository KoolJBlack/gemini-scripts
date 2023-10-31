import re

# ULM1B Signature
print("ULM1B Signature:")
ulm_signature = """

  func.func public @main(%arg0: tensor<1536xf32> {mhlo.sharding = "{replicated}"}, %arg1: tensor<256000xf32> {mhlo.sharding = "{replicated}"}, %arg2: tensor<1536x256000xf32> {mhlo.sharding = "{replicated}"}, %arg3: tensor<18x12288xf32> {mhlo.sharding = "{replicated}"}, %arg4: tensor<18x1536x12288xf32> {mhlo.sharding = "{replicated}"}, %arg5: tensor<18x12288xf32> {mhlo.sharding = "{replicated}"}, %arg6: tensor<18x1536x12288xf32> {mhlo.sharding = "{replicated}"}, %arg7: tensor<18x1536xf32> {mhlo.sharding = "{replicated}"}, %arg8: tensor<18x12288x1536xf32> {mhlo.sharding = "{replicated}"}, %arg9: tensor<18x1536xf32> {mhlo.sharding = "{replicated}"}, %arg10: tensor<18x1536xf32> {mhlo.sharding = "{replicated}"}, %arg11: tensor<18x1536xf32> {mhlo.sharding = "{replicated}"}, %arg12: tensor<18x1536xf32> {mhlo.sharding = "{replicated}"}, %arg13: tensor<18x3x1536x12x128xf32> {mhlo.sharding = "{replicated}"}, %arg14: tensor<18x128xf32> {mhlo.sharding = "{replicated}"}, %arg15: tensor<18x1536x12x128xf32> {mhlo.sharding = "{replicated}"}, %arg16: tensor<2xui32> {mhlo.sharding = "{replicated}"}, %arg17: tensor<1x1440xi32> {mhlo.sharding = "{replicated}"}, %arg18: tensor<1xi32> {mhlo.sharding = "{replicated}"}) -> (tensor<1x16xi32> {jax.result_info = "[<flat index 0>]"}, tensor<1x16x1504xi32> {jax.result_info = "[<flat index 1>]"}, tensor<1xi32> {jax.result_info = "[<flat index 2>]"}, tensor<1x16xf32> {jax.result_info = "[<flat index 3>]"}) {

"""
signature = ulm_signature.split("->")[0]
specs = re.findall(r"tensor\<[0-9a-z]*\>", signature)
for spec in specs:
    shape = spec[len("tensor<"):-1]
    if "x" not in shape:
        shape = "x" + shape
    print(f"  --input={shape}=0 \\")

print("\nGemini Signature:")
gemini_signature = """

  func.func public @main(%arg0: tensor<1536xf32> {mhlo.sharding = "{replicated}"}, %arg1: tensor<1536x256128xf32> {mhlo.sharding = "{replicated}"}, %arg2: tensor<11x1536x12288xf32> {mhlo.sharding = "{replicated}"}, %arg3: tensor<11x1536x12288xf32> {mhlo.sharding = "{replicated}"}, %arg4: tensor<11x12288x1536xf32> {mhlo.sharding = "{replicated}"}, %arg5: tensor<11x1536xf32> {mhlo.sharding = "{replicated}"}, %arg6: tensor<11x1536xf32> {mhlo.sharding = "{replicated}"}, %arg7: tensor<11x1536xf32> {mhlo.sharding = "{replicated}"}, %arg8: tensor<11x1536xf32> {mhlo.sharding = "{replicated}"}, %arg9: tensor<11x1536x256xf32> {mhlo.sharding = "{replicated}"}, %arg10: tensor<11x1536x6x256xf32> {mhlo.sharding = "{replicated}"}, %arg11: tensor<11x1536x6x256xf32> {mhlo.sharding = "{replicated}"}, %arg12: tensor<11x1536x256xf32> {mhlo.sharding = "{replicated}"}, %arg13: tensor<11x1536x12288xf32> {mhlo.sharding = "{replicated}"}, %arg14: tensor<11x1536x12288xf32> {mhlo.sharding = "{replicated}"}, %arg15: tensor<11x12288x1536xf32> {mhlo.sharding = "{replicated}"}, %arg16: tensor<11x1536xf32> {mhlo.sharding = "{replicated}"}, %arg17: tensor<11x1536xf32> {mhlo.sharding = "{replicated}"}, %arg18: tensor<11x1536xf32> {mhlo.sharding = "{replicated}"}, %arg19: tensor<11x1536xf32> {mhlo.sharding = "{replicated}"}, %arg20: tensor<11x1536x256xf32> {mhlo.sharding = "{replicated}"}, %arg21: tensor<11x1536x6x256xf32> {mhlo.sharding = "{replicated}"}, %arg22: tensor<11x1536x6x256xf32> {mhlo.sharding = "{replicated}"}, %arg23: tensor<11x1536x256xf32> {mhlo.sharding = "{replicated}"}, %arg24: tensor<2xui32> {mhlo.sharding = "{replicated}"}, %arg25: tensor<1x4096xi32> {mhlo.sharding = "{replicated}"}, %arg26: tensor<1xi32> {mhlo.sharding = "{replicated}"}) -> (tensor<1x1xi32> {jax.result_info = "[<flat index 0>]"}, tensor<1x1x5120xi32> {jax.result_info = "[<flat index 1>]"}, tensor<1xi32> {jax.result_info = "[<flat index 2>]"}, tensor<1x1xf32> {jax.result_info = "[<flat index 3>]"}) {

"""
signature = gemini_signature.split("->")[0]
specs = re.findall(r"tensor\<[0-9a-z]*\>", signature)
for spec in specs:
    shape = spec[len("tensor<"):-1]
    if "x" not in shape:
        shape = "x" + shape
    print(f"  --input={shape}=0 \\")
