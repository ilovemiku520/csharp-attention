# C# dot-product attention

[![Build and test](https://github.com/ilovemiku520/csharp-attention/actions/workflows/ci.yml/badge.svg)](https://github.com/ilovemiku520/csharp-attention/actions/workflows/ci.yml)

Given a **query**, how much should each **value** contribute to the answer? This small C# library compares the query with each **key**, converts the scores into weights that sum to one, and returns a weighted average of the values. Each row is one vector.

Use it to study the attention step in a Transformer, check a calculation by hand, or experiment with small matrices. [Attention.cs](src/Attention.cs) implements a single forward pass with `double[,]` arrays and no third-party dependencies. You supply the query, key, and value vectors. Training, learned projections, masking, and multiple heads are outside its scope.

## Try it

With the .NET 10 SDK, run these commands from the repository root.

```shell
dotnet run --project example -c Release
dotnet run --project tests -c Release
```

To use it in your own project, reference [Attention.csproj](src/Attention.csproj) (.NET Standard 2.1) or copy [Attention.cs](src/Attention.cs) into a compatible project.

```csharp
double[,] query = { { 1, 0 }, { 0, 0 } };
double[,] key   = { { 1, 0 }, { 0, 1 } };
double[,] value = { { 10 }, { 20 } };

var attention = new Attention();
var plain = attention.Forward(query, key, value);
var scaled = attention.ForwardScaled(query, key, value);
```

| Query | `Forward` | `ForwardScaled` |
| --- | ---: | ---: |
| [1, 0] | 12.689414 | 13.302385 |
| [0, 0] | 15.000000 | 15.000000 |

The first query gives the keys scores of 1 and 0. Softmax assigns about 73.1% of the weight to 10 and 26.9% to 20. Scaling narrows the score gap, moving the answer closer to 15. The second query scores both keys equally, so it returns their average in either mode.

## Choose a calculation

| Method | Formula | When to use it |
| --- | --- | --- |
| `Forward(Q, K, V)` | `softmax(Q Kᵀ) V` | Preserve the original unscaled calculation. |
| `ForwardScaled(Q, K, V)` | `softmax(Q Kᵀ / √d) V` | Use Transformer-style scaled dot-product attention. |

Softmax runs independently on each row. The table uses `m` queries, `n` key–value pairs, key width `d`, and value width `v`.

| Query | Key | Value | Output |
| --- | --- | --- | --- |
| m × d | n × d | n × v | m × v |

The query and key counts can differ, so the same method supports cross-attention. An empty query returns an empty output with the correct width. Keys and values must have at least one row and one column. Use finite inputs. Null or incompatible inputs raise argument exceptions. A non-finite dot product or weighted result raises `ArithmeticException`.

## Decode one token at a time

[AttentionKvCache](src/AttentionKvCache.cs) stores projected keys and values for one sequence and one attention head. Each call copies the new key and value into the cache, then computes the current query's attention over all tokens seen so far, including the new token. Earlier queries are never recomputed.

```csharp
var cache = new AttentionKvCache(capacity: 128, keyWidth: 2, valueWidth: 1);
var output = new double[1];
cache.ForwardStep(new double[] { 1, 0 }, new double[] { 1, 0 }, new double[] { 10 }, output);
// output[0] == 10 because the first token sees only itself.
cache.ForwardStep(new double[] { 0, 0 }, new double[] { 0, 1 }, new double[] { 20 }, output);
// output[0] == 15 because the second query weights both values equally.
cache.Reset(); // Reuse the same buffers for a new sequence.
```

The default uses the same scaling as `ForwardScaled`. Pass `scaled: false` to match `Forward`. Input and output spans can be reused between calls. A full cache raises `InvalidOperationException`. Failed steps preserve the token count, the prefix, and the caller's output. Use a separate cache for each concurrently decoded sequence.

For capacity `C`, the internal buffers hold `C × (d + v + 1) + v` doubles. At prefix length `n`, a step takes O(n × (d + v)) time and makes no managed allocations. The tests compare each decoded prefix against the dense calculation and measure allocations across 128 successive steps using preallocated inputs and output.

## What changed

- **Stable softmax.** Subtracting the largest score before exponentiation keeps the largest exponential at 1. Scores such as `[1000, 999]` and `[-1000, -1001]` produce the same valid weights. The dot products themselves must still fit in a `double`.
- **One row of scratch memory.** Each query reuses the same `n` doubles for scores and weights. Temporary storage drops from O(m × n) to O(n), excluding inputs and output. With 4,096 queries and keys, the scratch payload drops from 128 MiB to 32 KiB.
- **Sequential value reads.** The inner loop walks the columns of a value row while applying a single normalized weight. The calculation still takes O(m × n × (d + v)) time.

### Allocation check

The [test runner](tests/Program.cs) compares `Forward` against the [original square implementation](tests/OriginalAttention.cs) at 32 sequence lengths with an absolute tolerance of `1e-12`. It also checks scaling, extreme scores, unequal sequence lengths, invalid inputs, and allocations.

On .NET 10 x64 on Windows, one warmed-up call with three 512 × 8 matrices allocated the following managed memory, including the output. The input matrices were created before measurement.

| Implementation | Allocated bytes per call |
| --- | ---: |
| Original | 2,130,000 |
| One reusable row | 36,928 |

That is **98.3% less managed allocation** for this shape. The test uses `GC.GetAllocatedBytesForCurrentThread()`. Exact counts depend on the runtime. Execution time was not measured.

## License

Original contributions are licensed under [MIT + NO CLAUDE (MITNC-1.0)](LICENSE).
