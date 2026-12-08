"""Audit or prepare one regional g5.xlarge lane. This command never starts an instance."""

import argparse
import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from maxrl.lag_ops_worker import write_json

STUDY = "lag-window-v1"
GPU = "g5.xlarge"
AMI_PARAMETER = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
QUOTA = "L-DB2E81BA"


class AwsError(RuntimeError):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


class Aws:
    def __init__(self, cli, profile, region):
        self.cli, self.profile, self.region = cli, profile, region

    def __call__(self, service, operation, *args, absent=(), region=None):
        cmd = [
            self.cli,
            "--profile",
            self.profile,
            "--region",
            region or self.region,
            "--output",
            "json",
            "--no-cli-pager",
            service,
            operation,
            *map(str, args),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode:
            code = re.search(r"\(([^()]+)\) when calling", proc.stderr)
            if code and code.group(1) in absent:
                return None
            raise AwsError(f"{service} {operation}: {proc.stderr.strip()}", code.group(1) if code else None)
        return json.loads(proc.stdout) if proc.stdout.strip() else {}


def price(aws, service, filters, unit, suffix=""):
    rows = aws(
        "pricing",
        "get-products",
        "--service-code",
        service,
        "--filters",
        json.dumps([{"Type": "TERM_MATCH", "Field": k, "Value": v} for k, v in filters.items()]),
        region="us-east-1",
    )
    rates = set()
    for text in rows["PriceList"]:
        rec = json.loads(text)
        if not rec["product"]["attributes"]["usagetype"].endswith(suffix):
            continue
        for term in rec["terms"].get("OnDemand", {}).values():
            for dim in term["priceDimensions"].values():
                if dim["unit"] == unit and dim["beginRange"] == "0":
                    rates.add(float(dim["pricePerUnit"]["USD"]))
    if len(rates) != 1 or not all(math.isfinite(v) and v > 0 for v in rates):
        raise ValueError(f"Missing or ambiguous live {service} price for {filters}")
    return rates.pop()


def available_slots(aws, account):
    quota = aws("service-quotas", "get-service-quota", "--service-code", "ec2", "--quota-code", QUOTA)[
        "Quota"
    ]["Value"]
    orders = aws("ec2", "describe-instances", "--filters",
                 "Name=instance-state-name,Values=running,pending,stopping,shutting-down")[
        "Reservations"
    ]
    used = {}

    def add(t, n):
        family = t.split(".")[0]
        if re.fullmatch(r"g\d+[a-z]*|vt\d+[a-z]*", family):
            used[t] = used.get(t, 0) + n

    for order in orders:
        for i in order["Instances"]:
            if i.get("InstanceLifecycle", "on-demand") == "on-demand":
                add(i["InstanceType"], 1)
    reservations = aws("ec2", "describe-capacity-reservations")["CapacityReservations"]
    for r in reservations:
        if r["OwnerId"] == account and r["State"] in (
            "active",
            "assessing",
            "scheduled",
            "pending",
            "delayed",
        ):
            add(r["InstanceType"], r.get("AvailableInstanceCount", r["TotalInstanceCount"]))
    info = aws("ec2", "describe-instance-types", "--instance-types", *sorted({GPU, *used}))["InstanceTypes"]
    counts = {t["InstanceType"]: t["VCpuInfo"]["DefaultVCpus"] for t in info}
    gpu = next(t for t in info if t["InstanceType"] == GPU)
    if counts[GPU] != 4 or sum(g["Count"] for g in gpu["GpuInfo"]["Gpus"]) != 1:
        raise ValueError("Unexpected regional g5.xlarge specification")
    consumed = sum(n * counts[t] for t, n in used.items())
    return {
        "quota_vcpu": quota,
        "used_or_reserved_vcpu": consumed,
        "free_quota_slots": max(0, int(quota - consumed) // 4),
    }


def eligible_subnets(aws, requested=None, *, vpc=None, exclude_zone=None):
    areas = {
        r["Location"]
        for r in aws(
            "ec2",
            "describe-instance-type-offerings",
            "--location-type",
            "availability-zone",
            "--filters",
            "Name=instance-type,Values=" + GPU,
        )["InstanceTypeOfferings"]
    }
    opts = ["--subnet-ids", requested] if requested else ["--filters", "Name=default-for-az,Values=true"]
    if vpc and not requested:
        opts.append(f"Name=vpc-id,Values={vpc}")
    subnets = aws("ec2", "describe-subnets", *opts)["Subnets"]
    for subnet in sorted(subnets, key=lambda s: (s["AvailabilityZone"], s["SubnetId"])):
        if (
            subnet["AvailabilityZone"] not in areas or subnet["AvailabilityZone"] == exclude_zone
            or (vpc and subnet["VpcId"] != vpc)
            or (vpc and not subnet.get("DefaultForAz"))
            or subnet["State"] != "available"
            or subnet["AvailableIpAddressCount"] < 1
        ):
            continue
        tables = aws("ec2", "describe-route-tables", "--filters", f"Name=vpc-id,Values={subnet['VpcId']}")[
            "RouteTables"
        ]
        direct = [
            rt for rt in tables if any(a.get("SubnetId") == subnet["SubnetId"] for a in rt["Associations"])
        ]
        tables = direct or [rt for rt in tables if any(a.get("Main") for a in rt["Associations"])]
        if len(tables) == 1 and any(
            r.get("DestinationCidrBlock") == "0.0.0.0/0"
            and r.get("GatewayId", "").startswith("igw-")
            and r["State"] == "active"
            for r in tables[0]["Routes"]
        ):
            yield subnet


def subnet_choice(aws, requested=None):
    chosen = next(eligible_subnets(aws, requested), None)
    if chosen is None:
        raise ValueError("No public subnet with an internet gateway, free IPv4 address and g5.xlarge offering")
    return chosen


def a3_zone_configs(aws, base, report, *, requested=None):
    """Yield same-VPC training configs with only the primary network subnet changed."""
    if base["lane"] != "a3" or base["region"] != aws.region or base["template_version"] != "1":
        raise ValueError("Expected a regional a3 version-1 base template")
    (source,) = aws("ec2", "describe-launch-template-versions", "--launch-template-id",
                    base["launch_template"], "--versions", "1")["LaunchTemplateVersions"]
    data = source["LaunchTemplateData"]
    (interface,) = data["NetworkInterfaces"]
    if interface["SubnetId"] != report["subnet"] or data["InstanceType"] != GPU:
        raise ValueError("Primary launch template differs from provisioned subnet or instance type")
    (primary,) = aws("ec2", "describe-subnets", "--subnet-ids", report["subnet"])["Subnets"]
    used_zones = set()
    for subnet in eligible_subnets(aws, requested, vpc=primary["VpcId"], exclude_zone=primary["AvailabilityZone"]):
        zone = subnet["AvailabilityZone"]
        if zone in used_zones:
            continue
        used_zones.add(zone)
        name = f"{STUDY}-a3-{aws.region}-{subnet['SubnetId']}"
        tags = [{"Key": "Study", "Value": STUDY}, {"Key": "Lane", "Value": "a3"},
                {"Key": "SourceTemplate", "Value": base["launch_template"]}]
        desired = {**data, "NetworkInterfaces": [{**interface, "SubnetId": subnet["SubnetId"]}]}
        matches = aws("ec2", "describe-launch-templates", "--filters",
                      f"Name=launch-template-name,Values={name}")["LaunchTemplates"]
        if matches:
            (template,) = matches
            tagged(template.get("Tags", []), tags)
            template_id = template["LaunchTemplateId"]
            (version,) = aws("ec2", "describe-launch-template-versions", "--launch-template-id",
                             template_id, "--versions", "1")["LaunchTemplateVersions"]
            if version["LaunchTemplateData"] != desired:
                raise ValueError("Existing alternate template differs from the required version-1 configuration")
        else:
            template_id = aws("ec2", "create-launch-template", "--launch-template-name", name,
                              "--launch-template-data", json.dumps(desired), "--tag-specifications",
                              json.dumps([{"ResourceType": "launch-template", "Tags": tags}])
                              )["LaunchTemplate"]["LaunchTemplateId"]
        yield {**base, "launch_template": template_id, "availability_zone": zone, "subnet": subnet["SubnetId"]}


def worker_policy(bucket):
    arn = f"arn:aws:s3:::{bucket}"
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": "s3:ListBucket",
                "Resource": arn,
                "Condition": {"StringLike": {"s3:prefix": [STUDY, STUDY + "/*"]}},
            },
            {"Effect": "Allow", "Action": "s3:GetBucketLocation", "Resource": arn},
            {"Effect": "Allow", "Action": "s3:GetObject", "Resource": f"{arn}/{STUDY}/*"},
            {
                "Effect": "Allow",
                "Action": ["s3:PutObject", "s3:AbortMultipartUpload"],
                "Resource": [f"{arn}/{STUDY}/{sub}/*" for sub in ("jobs", "control", "banks")],
            },
        ],
    }


def tagged(items, expected):
    tags = {a["Key"]: a["Value"] for a in items}
    if any(tags.get(a["Key"]) != a["Value"] for a in expected):
        raise ValueError("Resource name is in use without the expected study/lane tags")


def bucket_setup(aws, bucket, account, tags, apply):
    exists = aws(
        "s3api",
        "head-bucket",
        "--bucket",
        bucket,
        "--expected-bucket-owner",
        account,
        absent=("404", "NoSuchBucket"),
    )
    if exists is None:
        if not apply:
            return False
        opts = (
            ["--create-bucket-configuration", json.dumps({"LocationConstraint": aws.region})]
            if aws.region != "us-east-1"
            else []
        )
        aws("s3api", "create-bucket", "--bucket", bucket, *opts)
        aws(
            "s3api",
            "put-bucket-tagging",
            "--bucket",
            bucket,
            "--expected-bucket-owner",
            account,
            "--tagging",
            json.dumps({"TagSet": tags}),
        )
    else:
        tagged(
            aws("s3api", "get-bucket-tagging", "--bucket", bucket, "--expected-bucket-owner", account)[
                "TagSet"
            ],
            tags,
        )
    region = (
        aws("s3api", "get-bucket-location", "--bucket", bucket, "--expected-bucket-owner", account)[
            "LocationConstraint"
        ]
        or "us-east-1"
    )
    if region != aws.region:
        raise ValueError("Existing staging bucket has a different region")
    block = {
        "BlockPublicAcls": True,
        "IgnorePublicAcls": True,
        "BlockPublicPolicy": True,
        "RestrictPublicBuckets": True,
    }
    public = aws(
        "s3api",
        "get-public-access-block",
        "--bucket",
        bucket,
        absent=("NoSuchPublicAccessBlockConfiguration",),
    )
    if (public or {}).get("PublicAccessBlockConfiguration") != block:
        if not apply:
            raise ValueError("Existing staging bucket public access block is incomplete")
        aws(
            "s3api",
            "put-public-access-block",
            "--bucket",
            bucket,
            "--expected-bucket-owner",
            account,
            "--public-access-block-configuration",
            json.dumps(block),
        )
    return True


def identity_setup(aws, name, bucket, tags, apply):
    trust = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}
        ],
    }
    role = aws("iam", "get-role", "--role-name", name, absent=("NoSuchEntity",))
    if role:
        tagged(role["Role"].get("Tags", []), tags)
        if role["Role"]["AssumeRolePolicyDocument"] != trust or role["Role"].get("PermissionsBoundary"):
            raise ValueError(
                "Existing study role differs from required EC2 trust or has a permissions boundary"
            )
        if aws("iam", "list-attached-role-policies", "--role-name", name)["AttachedPolicies"]:
            raise ValueError("Existing study role has additional permissions")
        policies = aws("iam", "list-role-policies", "--role-name", name)["PolicyNames"]
        if set(policies) - {"StudyStorage"}:
            raise ValueError("Unexpected study role inline policies")
    elif apply:
        aws(
            "iam",
            "create-role",
            "--role-name",
            name,
            "--assume-role-policy-document",
            json.dumps(trust),
            "--tags",
            json.dumps(tags),
        )
    if role or apply:
        policy = aws(
            "iam",
            "get-role-policy",
            "--role-name",
            name,
            "--policy-name",
            "StudyStorage",
            absent=("NoSuchEntity",),
        )
        if policy and policy["PolicyDocument"] != worker_policy(bucket):
            raise ValueError("Existing study inline policy differs; leaving it intact")
        if not policy and apply:
            aws(
                "iam",
                "put-role-policy",
                "--role-name",
                name,
                "--policy-name",
                "StudyStorage",
                "--policy-document",
                json.dumps(worker_policy(bucket)),
            )
    profile = aws("iam", "get-instance-profile", "--instance-profile-name", name, absent=("NoSuchEntity",))
    if profile:
        tagged(profile["InstanceProfile"].get("Tags", []), tags)
        roles = [r["RoleName"] for r in profile["InstanceProfile"]["Roles"]]
        if roles and roles != [name]:
            raise ValueError("Existing study instance profile contains another role")
    else:
        roles = []
        if apply:
            aws("iam", "create-instance-profile", "--instance-profile-name", name, "--tags", json.dumps(tags))
    if not roles and apply:
        aws("iam", "add-role-to-instance-profile", "--role-name", name, "--instance-profile-name", name)
    return bool(role and profile and roles) or apply


def network_setup(aws, name, subnet, tags, apply):
    rows = aws(
        "ec2",
        "describe-security-groups",
        "--filters",
        f"Name=group-name,Values={name}",
        f"Name=vpc-id,Values={subnet['VpcId']}",
    )["SecurityGroups"]
    if rows:
        (group,) = rows
        tagged(group.get("Tags", []), tags)
        if group["IpPermissions"]:
            raise ValueError("Existing study security group allows inbound traffic")
        return group["GroupId"]
    if not apply:
        return None
    return aws(
        "ec2",
        "create-security-group",
        "--group-name",
        name,
        "--description",
        "Outbound-only lag study workers",
        "--vpc-id",
        subnet["VpcId"],
        "--tag-specifications",
        json.dumps([{"ResourceType": "security-group", "Tags": tags}]),
    )["GroupId"]


def template_spec(image, profile, subnet, group, disk):
    return dict(
        ImageId=image["ImageId"],
        InstanceType=GPU,
        IamInstanceProfile={"Name": profile},
        NetworkInterfaces=[
            dict(
                DeviceIndex=0,
                SubnetId=subnet["SubnetId"],
                AssociatePublicIpAddress=True,
                Groups=[group],
                DeleteOnTermination=True,
            )
        ],
        BlockDeviceMappings=[
            {
                "DeviceName": image["RootDeviceName"],
                "Ebs": {
                    "VolumeSize": disk,
                    "VolumeType": "gp3",
                    "Encrypted": True,
                    "DeleteOnTermination": True,
                },
            }
        ],
        MetadataOptions=dict(HttpTokens="required", HttpEndpoint="enabled", HttpPutResponseHopLimit=1),
        InstanceInitiatedShutdownBehavior="terminate",
        Monitoring={"Enabled": False},
    )


def provision(aws, lane, out, *, apply=False, subnet_id=None, disk=100, cap=1.05):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,15}", lane) or not (50 <= disk <= 400):
        raise ValueError("Invalid lane name or disk size")
    identity = aws("sts", "get-caller-identity")
    account = identity["Account"]
    if not re.fullmatch(r"[0-9]{12}", account):
        raise ValueError("Expected a commercial AWS account")
    name = f"{STUDY}-{lane}-{aws.region}"
    bucket = f"{name}-{account}"
    tags = [{"Key": "Study", "Value": STUDY}, {"Key": "Lane", "Value": lane}]
    capacity = available_slots(aws, account)
    region = {"regionCode": aws.region}
    ec2_price = price(
        aws,
        "AmazonEC2",
        {
            **region,
            "instanceType": GPU,
            "operatingSystem": "Linux",
            "tenancy": "Shared",
            "preInstalledSw": "NA",
            "capacitystatus": "Used",
            "operation": "RunInstances",
        },
        "Hrs",
    )
    ebs_price = price(
        aws,
        "AmazonEC2",
        {**region, "volumeApiName": "gp3", "productFamily": "Storage"},
        "GB-Mo",
        "EBS:VolumeUsage.gp3",
    )
    ipv4_price = price(
        aws, "AmazonVPC", {**region, "group": "VPCPublicIPv4Address"}, "Hrs", "PublicIPv4:InUseAddress"
    )
    templates = aws(
        "ec2", "describe-launch-templates", "--filters", f"Name=launch-template-name,Values={name}"
    )["LaunchTemplates"]
    existing = None
    if templates:
        (template,) = templates
        tagged(template.get("Tags", []), tags)
        (existing,) = aws(
            "ec2",
            "describe-launch-template-versions",
            "--launch-template-id",
            template["LaunchTemplateId"],
            "--versions",
            "1",
        )["LaunchTemplateVersions"]
        ami = existing["LaunchTemplateData"]["ImageId"]
    else:
        ami = aws("ssm", "get-parameter", "--name", AMI_PARAMETER)["Parameter"]["Value"]
    images = aws("ec2", "describe-images", "--owners", "amazon", "--image-ids", ami)["Images"]
    (img,) = images
    if (
        img["Architecture"] != "x86_64"
        or img["State"] != "available"
        or img["RootDeviceType"] != "ebs"
        or img.get("ProductCodes")
        or not img["Name"].startswith("Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)")
    ):
        raise ValueError("Expected Amazon's available x86_64 Deep Learning Base OSS GPU AMI")
    roots = [b["Ebs"] for b in img["BlockDeviceMappings"] if b["DeviceName"] == img["RootDeviceName"]]
    disk = max(disk, roots[0]["VolumeSize"])
    all_in = ec2_price + ebs_price * disk / (28 * 24) + ipv4_price
    if apply and (capacity["free_quota_slots"] < 1 or all_in > cap):
        raise ValueError(
            f"Insufficient capacity or hourly allowance: {capacity}, rate {all_in:.5f}, limit {cap}"
        )
    subnet = subnet_choice(
        aws, subnet_id or (existing and existing["LaunchTemplateData"]["NetworkInterfaces"][0]["SubnetId"])
    )
    b = bucket_setup(aws, bucket, account, tags, apply)
    p = identity_setup(aws, name, bucket, tags, apply)
    group = network_setup(aws, name, subnet, tags, apply)
    desired = template_spec(img, name, subnet, group, disk)
    if existing:
        if existing["LaunchTemplateData"] != desired:
            raise ValueError("Existing study template differs from required version-1 configuration")
        template_id = existing["LaunchTemplateId"]
    elif apply:
        template_id = aws(
            "ec2",
            "create-launch-template",
            "--launch-template-name",
            name,
            "--version-description",
            "Pinned regional GPU study worker",
            "--launch-template-data",
            json.dumps(desired),
            "--tag-specifications",
            json.dumps([{"ResourceType": "launch-template", "Tags": tags}]),
        )["LaunchTemplate"]["LaunchTemplateId"]
    else:
        template_id = None
    report = dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        account=account,
        region=aws.region,
        **capacity,
        AMI=ami,
        availability_zone=subnet["AvailabilityZone"],
        subnet=subnet["SubnetId"],
        security_group=group,
        bucket_present=b,
        instance_profile_present=p,
        launch_template=template_id,
        root_gp3_gib=disk,
        compute_usd_hr=ec2_price,
        gp3_usd_gib_month=ebs_price,
        ipv4_usd_hr=ipv4_price,
        projected_worker_usd_hr=all_in,
        hourly_limit=cap,
        pricing_excludes=["object storage", "external transfers"],
        physical_capacity_confirmed=False,
    )
    if apply:
        from maxrl.lag_ops_aws import stage_source

        cfg = dict(
            aws_cli=aws.cli,
            profile=aws.profile,
            region=aws.region,
            lane=lane,
            launch_template=template_id,
            template_version="1",
            s3_workspace=f"s3://{bucket}/{STUDY}",
            repo="/opt/offpolicy-maxrl",
            root="/countdown/lag-window-v1",
        )
        if out.is_file():
            old = json.loads(out.read_text())
            if any(old.get(k) != v for k, v in cfg.items()):
                raise ValueError("Refusing to replace an unrelated AWS lane config")
        cfg.update(source_sha256=stage_source(cfg)["source_sha256"])
        write_json(out, cfg)
        report["config"] = str(out)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "provision"])
    p.add_argument("--aws-cli", default="/usr/local/bin/aws")
    p.add_argument("--profile", default="default")
    p.add_argument("--region")
    p.add_argument("--lane", default="a1")
    p.add_argument("--config", type=Path, required=True, help="External lane config destination")
    p.add_argument("--report", type=Path)
    p.add_argument("--subnet", help="Optional existing public subnet with a route to an internet gateway")
    p.add_argument("--disk-gib", type=int, default=100)
    p.add_argument("--max-hourly-usd", type=float, default=1.05)
    args = p.parse_args()
    region = (
        args.region
        or subprocess.check_output(
            [args.aws_cli, "configure", "get", "region", "--profile", args.profile], text=True
        ).strip()
    )
    report = provision(
        Aws(args.aws_cli, args.profile, region),
        args.lane,
        args.config,
        apply=args.action == "provision",
        subnet_id=args.subnet,
        disk=args.disk_gib,
        cap=args.max_hourly_usd,
    )
    if args.report:
        write_json(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
