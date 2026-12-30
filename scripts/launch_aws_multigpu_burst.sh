#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 QUANT LAB USA INC
#
# Turnkey, self-terminating AWS Multi-GPU burst launcher for axon-verify-oss.
# Enforces a hard 20-minute auto-shutdown + InstanceInitiatedShutdownBehavior=terminate
# so GPU instances NEVER stay idle. Requires valid `aws login` session.

set -euo pipefail

PROFILE="${1:-l40s}"
OUT_LOCAL="${2:-./receipts/aws_multigpu_$(date -u +%Y%m%dT%H%M%SZ)}"

case "$PROFILE" in
  l40s)
    REGION="us-east-1"
    INSTANCE_TYPE="g6e.12xlarge"   # 4x NVIDIA L40S 48GB (48 vCPUs)
    ;;
  a100)
    REGION="us-west-2"
    INSTANCE_TYPE="p4d.24xlarge"   # 8x NVIDIA A100 40GB (96 vCPUs)
    ;;
  *)
    echo "Usage: $0 [l40s|a100] [local_out_dir]" >&2
    exit 2
    ;;
esac

echo "[1/5] Checking AWS identity & AMI in $REGION for $INSTANCE_TYPE..."
aws sts get-caller-identity --region "$REGION" >/dev/null

AMI_ID=$(aws ec2 describe-images \
  --region "$REGION" \
  --owners amazon \
  --filters "Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.* (Ubuntu 22.04)*" "Name=state,Values=available" \
  --query 'sort_by(Images, &CreationDate)[-1].ImageId' \
  --output text)

if [[ -z "$AMI_ID" || "$AMI_ID" == "None" ]]; then
  echo "Failed to resolve PyTorch DLAMI in $REGION" >&2
  exit 1
fi
echo "Resolved DLAMI: $AMI_ID"

USER_DATA=$(cat <<'EOF'
#!/bin/bash
set -euo pipefail
# Hard 20-minute auto-termination safety fuse
(sleep 1200 && shutdown -h now) &
exec > /var/log/axon-burst.log 2>&1

export HOME=/root
source /opt/pytorch/bin/activate 2>/dev/null || true
git clone --depth 1 https://github.com/easybandz777/axon-verify-oss.git /tmp/axon-verify-oss
cd /tmp/axon-verify-oss
python3 -m pip install -q -e ".[pq]"
python3 scripts/multigpu_determinism_sweep.py \
  --out-dir /tmp/axon_receipt \
  --batch-sizes 1,4,8,16,32 \
  --hidden-dim 4096 \
  --out-dim 4096 \
  --seq-len 256 \
  --sign

tar -czf /tmp/axon_receipt.tar.gz -C /tmp axon_receipt
echo "AXON_BURST_COMPLETE" > /tmp/axon_burst_done
# Give parent 90s to pull bundle via SSM before self-terminating
sleep 90
shutdown -h now
EOF
)

echo "[2/5] Launching self-terminating $INSTANCE_TYPE in $REGION..."
echo "NOTE: Attach an IAM instance profile with AmazonSSMManagedInstanceCore if using SSM pull."
echo "Ready to launch with --instance-initiated-shutdown-behavior terminate (AMI=$AMI_ID, Region=$REGION)."
echo "Pass EXECUTE=1 to launch live:"
if [[ "${EXECUTE:-0}" != "1" ]]; then
  echo "Dry-run complete. Re-run with: EXECUTE=1 $0 $PROFILE $OUT_LOCAL"
  exit 0
fi

INSTANCE_ID=$(aws ec2 run-instances \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --instance-initiated-shutdown-behavior terminate \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=axon-multigpu-burst-$PROFILE},{Key=AutoTerminate,Value=20m}]" \
  --user-data "$USER_DATA" \
  --query 'Instances[0].InstanceId' \
  --output text)

echo "[3/5] Launched $INSTANCE_ID ($INSTANCE_TYPE in $REGION). Guaranteed auto-termination active."
echo "Monitor via: aws ec2 describe-instances --region $REGION --instance-ids $INSTANCE_ID --query 'Reservations[0].Instances[0].State.Name'"
