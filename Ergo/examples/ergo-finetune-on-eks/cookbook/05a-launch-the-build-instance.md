# 5a. Launch a temporary build instance

back to: [5. Build the training image](05-build-the-training-image.md) · then: [6. Reserve the GPU node and warm up](06-reserve-the-gpu-node-and-warm-up.md)

Use this page if you do not already have a Linux machine for [chapter 5](05-build-the-training-image.md). It creates
a temporary Amazon EC2 instance in the cluster's private subnet, with Docker, a 300 GB disk and permission to push
the training image. You build and push the image with chapter 5's steps 2 and 3, then come back here to remove the
instance and its access.

The reference build used one `g6e.12xlarge` with a 300 GB disk. The build does not use its GPUs; a comparable CPU-only
instance may work, but that is not the configuration tested here. The instance and disk cost about $20 for the two-hour
build. The commands below create billable resources, so run the clean-up in step 5 when the image is in Amazon ECR.

## Before you start

- [Chapter 4](04-prepare-the-cluster-and-the-jobs.md) is done. The instance runs in the cluster's private subnet and
  reaches the internet through the cluster's NAT gateway.
- Chapter 5's step 1, the merge-script tests on your own machine, is done; this page does not cover it.
- The AWS CLI and its [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html)
  are installed on your machine.
- `AWS_REGION` is the Region of your cluster, `A` is your 12-digit account ID, and your credentials can create EC2,
  IAM and ECR resources in that account. The commands below use `us-east-2`, as in
  [chapter 1](01-before-you-start.md); replace it with your Region.

## Step 1: Set the variables and create the ECR repository

Run on your machine:

```bash
export AWS_REGION=us-east-2
export AWS_DEFAULT_REGION="$AWS_REGION"
export A=<your-12-digit-account-id>
export CLUSTER_NAME=ergo-slim

aws ecr create-repository \
  --repository-name ergo-finetune \
  --region $AWS_REGION \
  --image-scanning-configuration scanOnPush=true \
  --tags Key=project,Value=ergo-finetune
```

If the repository already exists, skip the `create-repository` command.

## Step 2: Create the instance role and security group

The instance role can push only to the `ergo-finetune` repository and use Systems Manager. The security group has no
inbound rules; you reach the instance through Session Manager.

```bash
cat > /tmp/ergo-build-trust.json <<'EOF'
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": { "Service": "ec2.amazonaws.com" },
    "Action": "sts:AssumeRole"
  }]
}
EOF

cat > /tmp/ergo-build-policy.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "ecr:GetAuthorizationToken",
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "ecr:BatchCheckLayerAvailability",
        "ecr:GetDownloadUrlForLayer",
        "ecr:BatchGetImage",
        "ecr:InitiateLayerUpload",
        "ecr:UploadLayerPart",
        "ecr:CompleteLayerUpload",
        "ecr:PutImage"
      ],
      "Resource": "arn:aws:ecr:${AWS_REGION}:${A}:repository/ergo-finetune"
    }
  ]
}
EOF

aws iam create-role \
  --role-name ergo-image-build \
  --assume-role-policy-document file:///tmp/ergo-build-trust.json

aws iam put-role-policy \
  --role-name ergo-image-build \
  --policy-name push-ergo-image \
  --policy-document file:///tmp/ergo-build-policy.json

aws iam attach-role-policy \
  --role-name ergo-image-build \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore

aws iam create-instance-profile --instance-profile-name ergo-image-build
aws iam add-role-to-instance-profile \
  --instance-profile-name ergo-image-build \
  --role-name ergo-image-build

VPC=$(aws eks describe-cluster \
  --name "$CLUSTER_NAME" \
  --query cluster.resourcesVpcConfig.vpcId \
  --output text)

SUBNET=$(aws ec2 describe-subnets \
  --filters Name=vpc-id,Values="$VPC" 'Name=tag:Name,Values=*SubnetPrivate*' \
  --query 'Subnets[0].SubnetId' \
  --output text)

SG=$(aws ec2 create-security-group \
  --group-name ergo-image-build \
  --description "Ergo image build, no inbound rules" \
  --vpc-id "$VPC" \
  --query GroupId \
  --output text)

echo "Security group: $SG"
```

Keep the braces around `${AWS_REGION}` and `${A}` in the policy. In zsh, `$A:repository` is read as a parameter
modifier and produces an invalid ARN, which `put-role-policy` rejects with `MalformedPolicyDocument`.

The private subnet must have a route to the cluster's NAT gateway. If `aws ec2 create-security-group` says the group
already exists, use its ID for `SG` instead.

## Step 3: Launch the build instance

The user-data script installs Docker and Git on Amazon Linux 2023. The 300 GB volume is deleted with the instance.

```bash
cat > /tmp/ergo-build-user-data.sh <<'EOF'
#!/bin/bash
dnf install -y docker git
systemctl enable --now docker
EOF

AMI=$(aws ssm get-parameter \
  --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
  --query Parameter.Value \
  --output text)

sleep 15  # let the new instance profile become visible to Amazon EC2

INSTANCE_ID=$(aws ec2 run-instances \
  --image-id "$AMI" \
  --instance-type g6e.12xlarge \
  --subnet-id "$SUBNET" \
  --security-group-ids "$SG" \
  --iam-instance-profile Name=ergo-image-build \
  --metadata-options HttpTokens=required \
  --user-data file:///tmp/ergo-build-user-data.sh \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=300,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=ergo-image-build},{Key=project,Value=ergo-finetune}]' \
  --query 'Instances[0].InstanceId' \
  --output text)

echo "Instance: $INSTANCE_ID"

aws ec2 wait instance-status-ok --instance-ids "$INSTANCE_ID"
```

Wait until Session Manager reports `Online`, repeating the command if needed:

```bash
aws ssm describe-instance-information \
  --filters Key=InstanceIds,Values="$INSTANCE_ID" \
  --query 'InstanceInformationList[0].PingStatus' \
  --output text
```

Keep this shell open: the clean-up uses `INSTANCE_ID` and `SG`.

## Step 4: Connect, then build and push with chapter 5

Connect to the instance:

```bash
aws ssm start-session --target "$INSTANCE_ID"
```

Inside the Session Manager shell, check that Docker and the 300 GB volume are ready:

```bash
sudo docker info >/dev/null && echo "Docker is ready"
df -h /
```

If Docker is not ready, wait for the instance's user-data script to finish and try again.

Now build and push the image with chapter 5, in this Session Manager shell:

1. [Chapter 5, step 2](05-build-the-training-image.md#step-2-build-the-training-image): become root and build. The
   build takes about two hours and keeps running in the background if the session ends.
2. [Chapter 5, step 3](05-build-the-training-image.md#step-3-push-the-image-to-amazon-ecr): push. Skip its
   `create-repository` command; step 1 of this page already created the repository, and this instance's role can
   push images but can't create repositories.
3. Chapter 5's [validation](05-build-the-training-image.md#validation), from your own machine.

Then come back here for step 5.

## Step 5: Remove the build instance and its access

Run on your machine in the shell where `INSTANCE_ID` and `SG` are still set. In a new shell, look them up first:

```bash
INSTANCE_ID=$(aws ec2 describe-instances \
  --filters Name=tag:Name,Values=ergo-image-build Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=ergo-image-build \
  --query 'SecurityGroups[0].GroupId' --output text)
echo "INSTANCE_ID=$INSTANCE_ID SG=$SG"
```

Then remove them:

```bash
aws ec2 terminate-instances --instance-ids "$INSTANCE_ID"
aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
aws ec2 delete-security-group --group-id "$SG"

aws iam remove-role-from-instance-profile \
  --instance-profile-name ergo-image-build \
  --role-name ergo-image-build
aws iam delete-instance-profile --instance-profile-name ergo-image-build
aws iam detach-role-policy \
  --role-name ergo-image-build \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam delete-role-policy \
  --role-name ergo-image-build \
  --policy-name push-ergo-image
aws iam delete-role --role-name ergo-image-build
```

Keep the ECR repository and image. The warm-up, training and merge jobs use them. Chapter 5 is now done: go to
[chapter 6](06-reserve-the-gpu-node-and-warm-up.md).

## Troubleshooting

| What you see | Likely cause | Fix |
|---|---|---|
| `InsufficientInstanceCapacity` | no capacity for this instance type in the subnet's zone | set `SUBNET` to a private subnet in another zone (add `Name=availability-zone,Values=<zone>` to the step 2 filter, for example `us-east-2b`) and launch again. If every zone fails, try `r7i.12xlarge` |
| `Instance:` is empty, then `InvalidInstanceID.Malformed` | `run-instances` failed; nothing was launched | fix the error above it and launch again |
| `MalformedPolicyDocument` | `A` or `AWS_REGION` unset, or `$A:repository` without braces in zsh | write the policy again as in step 2, then rerun `put-role-policy` |
| `EntityAlreadyExists`, `LimitExceeded` or `InvalidGroup.Duplicate`, and `SG` is empty | step 2 ran twice | nothing to create; look up `SG` as in step 5 |
| `SessionManagerPlugin is not found` | the plugin isn't installed | `brew install --cask session-manager-plugin`, or connect from the EC2 console |
| `docker info` says `permission denied` | `ssm-user` isn't in the `docker` group | use `sudo docker info` |
| `sudo docker info` can't connect, or `docker: command not found` | the user-data script is still installing Docker | wait a minute and try again |
