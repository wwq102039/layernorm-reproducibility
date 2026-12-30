# Identifiability, image panels and numerical sensitivity

Run `python early/verify.py` and `python early/test_geometry.py -q` from the repository root. Both are included in the main verifier. They require NumPy and a CPU. They do not read external datasets.

## Tables 1 and 2

The four policies name the saved statistics used in a backward pass. R keeps the reciprocal standard deviation at FP32 and M keeps the mean at FP32. In this example, the input is (−6, −5, 3), the scale is all ones, the bias is zero and epsilon is 1e−6. The two upstream gradients are (2, −3, 1) and (2, −3, 2). This directed change is separate from the alternating probe used in later experiments.

`witness.py` uses exact rational arithmetic. A floating-point calculation only proposes the candidate rounding cell. The code verifies strict inclusion using the midpoints to the two adjacent values. For reciprocal square roots it squares the positive endpoints. The first observation has identical FP16 words for every component of all three gradients in all four states. The second separates all four input gradients. The output prints the minimum distance to a rounding boundary across all components and states.

`witness_cuda.csv` records 32 summaries from two software stacks, two sources of statistics, two probes and four policies. Each summarizes 25 repeated calls. The verifier checks the reported repetition counts and all gradient words. A native forward pass may produce slightly different FP32 statistics from the supplied values.

To **repeat the small experiment on a GPU**, run `python early/replay_cuda.py` with CUDA-enabled PyTorch. The script runs 400 backward calls on the first visible GPU and checks all gradient words. The tested combinations were PyTorch 2.2.0 with CUDA 11.8 and PyTorch 2.9.1 with CUDA 12.8 on an RTX 4050 Laptop GPU. This example uses the ATen backward interface, whose behavior may change across versions.

## Table 3

`panels.csv` indexes 200 distinct validation images from [Imagenette](https://github.com/fastai/imagenette). A and B contain four images per class per model, C contains two. Image indices are local to a model and panel. The two models use different images. The checker compares file, decoded RGB and transformed tensor digests across all panels. The member digest uses a panel-specific prefix, so only the other digests support cross-panel checks.

If you have the official `imagenette2-320.tgz` archive, you can match its members to the manifest offline. Add `--list` to display the mapping locally.

```sh
python early/locate_images.py /path/to/imagenette2-320.tgz
```

As of v1.1.0 the checker also loads [100 panel D rows](../network/data/sample/images.csv), for 300 distinct images across A–D. The member prefix for D is `v25/D/122929/`. The checker matches filenames by their prefixed SHA-256 values and checks file bytes. It does not re-run decoding or transforms. The study used torchvision 0.24.1 and the standard transforms for `ViT_B_16_Weights.IMAGENET1K_V1` and `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`. Their respective resize sizes were 256 and 236, followed by a center crop to 224. Images were grouped by class, sorted using a panel-specific hash and allocated alternately after excluding earlier images. The historical exclusion lists and pretrained weights are outside this release.

## Figure 1 and the stability criterion

`orders.csv.gz` pairs original and reversed row orders for MaxViT-T. Batch 0 was a pilot. Batches 1–15 each contribute 45 sites in two formats on a single CPU thread. Both arms use the original templates and input gradient. The second recomputes the affine gradients in FP32 before casting back. Each row contains the four joint scores for each order, recorded winners and the number of changed scale-gradient words. The verifier resamples 15 paired batches 10,000 times using seed 122211.

`bounds.csv.gz` stores three rival comparisons for every native winner. For integer-scaled scale gradient a, winner template k and rival j, write the input-score gap as h/l with l positive. The stored integers are

- norm2 = ‖a‖²
- c = h ‖a‖² + l (‖a−j‖² − ‖a−k‖²)
- t = ‖h a + l (k−j)‖²

At displacement length r the minimum scaled gap is c − 2r√t + hr². `Edge.strict` checks strict positivity on the closed ball, including an interior minimum when applicable. The radius is ‖a‖ times 2⁻¹¹ for FP16 or 2⁻⁸ for BF16. The moving denominator matters. For example, 0.6/4 − 1/8 is positive while 0.6/4.84 − 1/8 is negative. The 191 stable decisions include 104 errors against the known low policy. The released coefficients let readers re-evaluate the inequality. Reconstructing them from the observed gradients would require the source tensors.

## Table 4

`software.csv.gz` pairs 14,272 controlled cases across the two builds on the same RTX 4050. The key is model, input fingerprint and policy. Scores record original input-only, original joint and reversed joint comparisons. The columns `dx_fp` and `observed` encode equality within a single input and build, separately for dX and for the gradient triplet. Their integer labels have no meaning across inputs. Eight indistinguishable ViT triplet pairs give a ceiling of 7,992 correct labels in 8,000 equally weighted cases when record IDs are hidden.

The SwinV2 weight calculation converts each stored binary64 score to an exact fraction and intersects the strict affine constraints for every true class against every rival. The lower and upper bounds conflict. This result applies to these archived scores. Both the framework and CUDA stack changed between runs.
