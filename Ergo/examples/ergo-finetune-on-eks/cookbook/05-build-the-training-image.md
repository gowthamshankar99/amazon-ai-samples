# 5. Build the training image

previous: [4. Prepare the cluster and the jobs](04-prepare-the-cluster-and-the-jobs.md) · next: [6. Reserve the GPU node and warm up](06-reserve-the-gpu-node-and-warm-up.md)

The training and merge jobs run in one container image: [NVIDIA NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel)
at a fixed commit. This chapter builds that image and pushes it to Amazon ECR, so that it is ready before the GPU
reservation starts.

## Time and cost

- About 2 hours: 1 hour 45 minutes for the build, under 10 minutes for the push.
- One EC2 instance for that time. This cookbook built the image on a `g6e.12xlarge` (48 vCPUs), which is $10.49 an
  hour on demand in us-east-2, so about $20. See [Amazon EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/).
- The image stays in Amazon ECR: 16.9 GB, under $2 a month.

## Before you start

- [Chapter 4](04-prepare-the-cluster-and-the-jobs.md) is done.
- You have a Linux instance with the items below. If you don't, do step 1 here, then follow
  [5a. Launch a temporary build instance](05a-launch-the-build-instance.md): it creates one in the cluster's private
  subnet and sends you back to step 2.
  - Docker, for example from the *Deep Learning Base OSS Nvidia Driver GPU AMI*;
  - 300 GB of disk. On this cookbook's instance, the image, its build cache and one other image used 166 GB;
  - outbound internet access, to reach `nvcr.io`, GitHub and Docker Hub. If your account uses
    [VPC Block Public Access](https://docs.aws.amazon.com/vpc/latest/userguide/security-vpc-bpa.html), the
    instance needs a NAT gateway;
  - permission to push to one Amazon ECR repository.
- The commands in steps 2 and 3 run on that instance as `root`.

The build compiles for a long time, so more vCPUs make it faster. Nothing in this chapter runs on a GPU. This
cookbook used a GPU instance type only because one was at hand; a CPU instance of the same size was not tried.

Any Region works for the build. Push the image to the Region where you train.

## The design choice that makes the rest possible

In the 4-bit Ergo weights, only the routed experts are 4-bit. The attention layers and the dense feed-forward layers
are ordinary BF16 numbers.

| LoRA trains | Can the adapter be merged into the weights? | Can vLLM serve the result? |
|---|---|---|
| Attention, dense feed-forward **and** the routed experts (NVIDIA's recipe) | No. NeMo AutoModel has no merged export for 4-bit experts | No |
| Attention and dense feed-forward only (**this cookbook**) | Yes, by adding the update to the BF16 tensors | Yes. The files keep the same names and formats |

This cookbook leaves the routed experts out of LoRA. The cost is that fine-tuning can't change them. The gain is a
fine-tuned model that you can serve exactly as the [inference sample](../../ergo-on-eks/README.md) serves the
original.

## Step 1: Test the merge script

[`train/merge_adapter.py`](../train/merge_adapter.py) is this sample's own code: it writes the fine-tuned copy of
the weights. Test it on your own machine, in the sample's folder with the virtual environment from chapter 2 active:

```bash
pip install -r train/requirements.txt
python -m pytest train -q
```

**Expected output:**

> `15 passed in 2.18s`

The tests build small weight files and check, for example, that the update is added to every target tensor, that the
shared expert's two matrices are merged transposed, that every other tensor is byte-identical afterwards, and that an
adapter trained on the routed experts is refused.

## Step 2: Build the training image

On the build instance, become root first. Run this line on its own and wait for the `[root@...]#` prompt:

```bash
sudo -i
```

`sudo -i` starts a new shell, and lines pasted while it starts are lost, so paste the build commands only after the
root prompt appears:

```bash
mkdir -p /work && cd /work
git clone https://github.com/NVIDIA-NeMo/Automodel.git
cd Automodel && git checkout 6f989ad8176cd9c2859d27e4af2026489ac498b3

nohup env DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile \
  --build-arg BASE_IMAGE=pytorch --build-arg TE_WITH_NCCL_EP=1 \
  --build-arg 'TE_CUDA_ARCHS=80;100' \
  --build-arg TE_BUILD_MAX_JOBS=24 --build-arg TE_BUILD_THREADS_PER_JOB=2 \
  --build-arg FA3_MAX_JOBS=24 --build-arg UV_SYNC_MAX_JOBS=24 \
  -t ergo-finetune:nemo-6f989ad . > /work/build.log 2>&1 &

tail -f /work/build.log
```

`nohup ... &` runs the build in the background, so it keeps going if your connection to the instance ends; a Session
Manager session closes after 20 idle minutes by default. Press Ctrl-C to stop watching the log, not the build. To check
on it from a new session, run `sudo tail /work/build.log`.

The build is done when the log ends with a line that names `ergo-finetune:nemo-6f989ad` and this shows the image:

```bash
docker images ergo-finetune
```

**Example output:**

> ```
> REPOSITORY      TAG            SIZE
> ergo-finetune   nemo-6f989ad   52.9GB
> ```

The Dockerfile is NVIDIA's, unchanged. The build took 1 hour 45 minutes on 48 vCPUs. Its longest steps:

| Step | Time |
|---|---|
| Transformer Engine | 28 minutes |
| Attention kernel wheels | 28 minutes |
| Python packages | 21 minutes |
| DeepEP and HybridEP | 12 minutes |

| Build argument | Why |
|---|---|
| `BASE_IMAGE=pytorch`, `TE_WITH_NCCL_EP=1` | the arguments NVIDIA's own build uses. Without `BASE_IMAGE=pytorch` the build stops with `pip: command not found` |
| `TE_CUDA_ARCHS=80;100` | compile Transformer Engine for two GPU generations, one of them the B200's. The default compiles four |
| the `*_JOBS` arguments | use more of the instance's CPUs. Lower them on a smaller instance |

## Step 3: Push the image to Amazon ECR

Still as `root` on the build instance. If you opened a new session, run `sudo -i` on its own first. Create the
repository, unless it already exists:

```bash
export AWS_REGION=us-east-2
aws ecr create-repository --repository-name ergo-finetune --region $AWS_REGION \
  --image-scanning-configuration scanOnPush=true --tags Key=project,Value=ergo-finetune
```

Skip that command if you followed [5a](05a-launch-the-build-instance.md): its step 1 created the repository from your
machine, and the instance's role can push images but can't create repositories. Then push:

```bash
export AWS_REGION=us-east-2
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REG=$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $REG
docker tag ergo-finetune:nemo-6f989ad $REG/ergo-finetune:nemo-6f989ad
docker push $REG/ergo-finetune:nemo-6f989ad
```

**Expected output:** the push ends with a line that starts `nemo-6f989ad: digest: sha256:`. It took under 10 minutes.

When the validation below passes, terminate the build instance. If you launched it with 5a, do
[its step 5](05a-launch-the-build-instance.md#step-5-remove-the-build-instance-and-its-access), which also removes its
role and security group.

## Validation

From your own machine:

```bash
aws ecr describe-images --repository-name ergo-finetune --region $AWS_REGION \
  --image-ids imageTag=nemo-6f989ad --query 'imageDetails[0].imageSizeInBytes' --output text
```

**Example output**, the compressed size in bytes (16.9 GB):

> `16879824628`

## What was created

| Item | Where | Keep it? |
|---|---|---|
| Training image `ergo-finetune:nemo-6f989ad` | your Amazon ECR repository | yes, the training and merge jobs use it |
| The build instance | your account | no. Terminate it; it is billed while it runs |

## How it works

**What is in the image.** NeMo AutoModel and its dependencies: PyTorch, Transformer Engine, and the libraries that
move tokens between GPUs for the routed experts. The training loop, the 4-bit weight loader and the LoRA code are
all NeMo AutoModel's. This sample adds three files at run time, mounted into the container by the jobs in
[chapter 4](04-prepare-the-cluster-and-the-jobs.md): the recipe
[`train/ergo_banking77_lora_mxfp4.yaml`](../train/ergo_banking77_lora_mxfp4.yaml), the merge script, and a script
that builds a small stand-in model for the warm-up in [chapter 6](06-reserve-the-gpu-node-and-warm-up.md).

**How the merge works.** For each adapted layer, LoRA trains two small matrices, A and B. The merge computes
`scale × B × A`, adds it to the layer's weight, and writes the result in the weight's own format. `scale` is
`lora_alpha / r` from `adapter_config.json`, 2.0 with this recipe. Files with no adapted tensor are copied. In the
full release, 64 of the 65 weight files hold an adapted tensor, so the merge rewrites nearly all 626 GB and needs
that much free disk.

**Why the merged model is not exactly the trained model.** Stored as BF16, a number keeps about 3 significant
digits. Adding a small update to a BF16 weight and storing the sum as BF16 rounds it. The merge report's
`update_lost_to_rounding` measures how much of the update the rounding removed. A value near 1 means the update was
too small to survive the merge, which can happen with a very low learning rate. [Chapter 9](09-merge-serve-and-compare.md)
shows the value for this cookbook's run and scores the merged model itself, so any loss of this kind is in the
result.

## Troubleshooting

| What you see | Likely cause | Fix |
|---|---|---|
| `docker pull` or `git clone` times out | no outbound internet. VPC Block Public Access stops traffic through an internet gateway | route the subnet through a NAT gateway; don't switch the protection off |
| The build stops with `pip: command not found` | the Dockerfile's default base image | add `--build-arg BASE_IMAGE=pytorch --build-arg TE_WITH_NCCL_EP=1` |
| The build is slow on `automodel_dep 1/6` (22 of 115 files after 19 minutes) | Transformer Engine is compiling for four GPU generations with 8 jobs | add the `TE_CUDA_ARCHS` and `TE_BUILD_*` arguments from step 2 |
| The build runs out of disk | the 52.9 GB image and its build cache need more than a default volume has | use a 300 GB volume |
| `tail: cannot open '/work/build.log'` and no `git clone` output | `sudo -i` was pasted with the build commands, which were lost | at the root prompt, paste them again |
| The build stopped when the session closed | it ran without `nohup ... &` | run the step 2 build again; Docker reuses finished layers |
| The build fails with `Killed` or out of memory | too many parallel compile jobs | lower the `*_MAX_JOBS` arguments, for example to 12 |
| `create-repository` says `RepositoryAlreadyExistsException` or `AccessDeniedException` | the repository exists, or the instance's role can't create one (5a) | skip it, or create it from your machine as in 5a's step 1 |
| `python -m pytest train` fails with `No module named 'torch'` | `train/requirements.txt` isn't installed | run the `pip install` line in step 1 |
| `merge_adapter.py` later says `adapter module ... is not one this script can merge` | the adapter was trained with `"*.experts"` in `target_modules` | train with the four targets in this sample's recipe |
