"""Local regressions for regional inventory and idempotent study-only provisioning."""

import json

import pytest

from scripts import lag_ops_provision as p


class FakeAws:
    cli = "/usr/local/bin/aws"
    region = "us-east-2"
    profile = "default"

    def __init__(self):
        self.actions = []
        self.objects = {}
        self.quota = 8
        self.instance_rows = []
        self.reservations = []
        self.subnet = dict(
            AvailabilityZone="us-east-2a",
            SubnetId="subnet-1",
            VpcId="vpc-1",
            State="available",
            AvailableIpAddressCount=30,
        )
        self.image = dict(
            ImageId="ami-1",
            Architecture="x86_64",
            State="available",
            RootDeviceType="ebs",
            Name="Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) date",
            RootDeviceName="/dev/sda1",
            BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 80}}],
        )

    def __call__(self, service, action, *args, **kwargs):
        self.actions.append(action)
        get = lambda key: args[args.index(key) + 1]
        val = lambda key: json.loads(get(key))
        o = self.objects
        if action == "get-caller-identity":
            return {"Account": "123456789012"}
        if action == "get-service-quota":
            return {"Quota": {"Value": self.quota}}
        if action == "describe-instances":
            return {"Reservations": [{"Instances": self.instance_rows}]}
        if action == "describe-capacity-reservations":
            return {"CapacityReservations": self.reservations}
        if action == "describe-instance-types":
            return {
                "InstanceTypes": [
                    {
                        "InstanceType": p.GPU,
                        "VCpuInfo": {"DefaultVCpus": 4},
                        "GpuInfo": {"Gpus": [{"Count": 1}]},
                    }
                ]
            }
        if action == "get-products":
            filters = {r["Field"]: r["Value"] for r in val("--filters")}
            sku, unit, price = (
                ("BoxUsage", "Hrs", 1.006)
                if "instanceType" in filters
                else (
                    ("USE2-EBS:VolumeUsage.gp3", "GB-Mo", 0.08)
                    if "volumeApiName" in filters
                    else ("USE2-PublicIPv4:InUseAddress", "Hrs", 0.005)
                )
            )
            return {
                "PriceList": [
                    json.dumps(
                        {
                            "product": {"attributes": {"usagetype": sku}},
                            "terms": {
                                "OnDemand": {
                                    "t": {
                                        "priceDimensions": {
                                            "d": {
                                                "beginRange": "0",
                                                "unit": unit,
                                                "pricePerUnit": {"USD": str(price)},
                                            }
                                        }
                                    }
                                }
                            },
                        }
                    )
                ]
            }
        if action == "get-parameter":
            return {"Parameter": {"Value": "ami-1"}}
        if action == "describe-images":
            return {"Images": [self.image]}
        if action == "describe-instance-type-offerings":
            return {"InstanceTypeOfferings": [{"Location": "us-east-2a"}]}
        if action == "describe-subnets":
            return {"Subnets": [self.subnet]}
        if action == "describe-route-tables":
            return {
                "RouteTables": [
                    {
                        "Associations": [{"Main": True}],
                        "Routes": [
                            {"DestinationCidrBlock": "0.0.0.0/0", "GatewayId": "igw-1", "State": "active"}
                        ],
                    }
                ]
            }
        if action == "head-bucket":
            return {} if "bucket" in o else None
        if action == "create-bucket":
            o["bucket"] = True
            return {}
        if action == "put-bucket-tagging":
            o["tagset"] = val("--tagging")
            return {}
        if action == "get-bucket-tagging":
            return o["tagset"]
        if action == "get-bucket-location":
            return {"LocationConstraint": self.region}
        if action == "get-public-access-block":
            return o.get("public")
        if action == "put-public-access-block":
            o["public"] = {"PublicAccessBlockConfiguration": val("--public-access-block-configuration")}
            return {}
        if action == "get-role":
            return o.get("role")
        if action == "create-role":
            o["role"] = {
                "Role": {
                    "Tags": val("--tags"),
                    "AssumeRolePolicyDocument": val("--assume-role-policy-document"),
                }
            }
            return {}
        if action == "list-attached-role-policies":
            return {"AttachedPolicies": []}
        if action == "list-role-policies":
            return {"PolicyNames": ["StudyStorage"]}
        if action == "get-role-policy":
            return o.get("policy")
        if action == "put-role-policy":
            o["policy"] = {"PolicyDocument": val("--policy-document")}
            return {}
        if action == "get-instance-profile":
            return o.get("profile")
        if action == "create-instance-profile":
            o["profile"] = {"InstanceProfile": {"Tags": val("--tags"), "Roles": []}}
            return {}
        if action == "add-role-to-instance-profile":
            o["profile"]["InstanceProfile"]["Roles"] = [{"RoleName": get("--role-name")}]
            return {}
        if action == "describe-security-groups":
            return {"SecurityGroups": [o["sg"]] if "sg" in o else []}
        if action == "create-security-group":
            o["sg"] = {"GroupId": "sg-1", "Tags": val("--tag-specifications")[0]["Tags"], "IpPermissions": []}
            return {"GroupId": "sg-1"}
        if action == "describe-launch-templates":
            return {"LaunchTemplates": [o["template"]] if "template" in o else []}
        if action == "create-launch-template":
            o["template"] = {"LaunchTemplateId": "lt-1", "Tags": val("--tag-specifications")[0]["Tags"]}
            o["version"] = {"LaunchTemplateId": "lt-1", "LaunchTemplateData": val("--launch-template-data")}
            return {"LaunchTemplate": o["template"]}
        if action == "describe-launch-template-versions":
            return {"LaunchTemplateVersions": [o["version"]]}
        raise AssertionError(action)


def test_audit_and_repeat_provision(monkeypatch, tmp_path):
    aws = FakeAws()
    cfg = tmp_path / "a1.json"
    report = p.provision(aws, "a1", cfg)
    assert not aws.objects and not cfg.exists() and report["free_quota_slots"] == 2
    monkeypatch.setattr("maxrl.lag_ops_aws.stage_source", lambda _: {"source_sha256": "a" * 64})
    p.provision(aws, "a1", cfg, apply=True)
    assert json.loads(cfg.read_text())["launch_template"] == "lt-1"
    template = aws.objects["version"]["LaunchTemplateData"]
    assert template["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"]
    assert template["MetadataOptions"]["HttpTokens"] == "required"
    writes = [
        s for s in aws.objects["policy"]["PolicyDocument"]["Statement"] if "s3:PutObject" in s["Action"]
    ]
    assert all("/lag-window-v1/" in v for v in writes[0]["Resource"])
    assert all("source-bundles" not in v and "/ready/" not in v for v in writes[0]["Resource"])
    aws.actions.clear()
    p.provision(aws, "a1", cfg, apply=True)
    assert all(
        not a.startswith(("create", "put", "add", "run", "modify", "delete", "terminate"))
        for a in aws.actions
    )


def test_capacity_price_and_ownership_stops(tmp_path):
    aws = FakeAws()
    cfg = tmp_path / "a1.json"
    aws.reservations = [
        dict(
            State="active",
            OwnerId="123456789012",
            InstanceType=p.GPU,
            AvailableInstanceCount=1,
            TotalInstanceCount=2,
        )
    ]
    aws.instance_rows = [dict(InstanceType=p.GPU)]
    assert p.available_slots(aws, "123456789012")["free_quota_slots"] == 0
    with pytest.raises(ValueError, match="Insufficient capacity"):
        p.provision(aws, "a1", cfg, apply=True)
    assert not aws.objects
    aws.reservations = []
    aws.instance_rows = []
    with pytest.raises(ValueError, match="hourly allowance"):
        p.provision(aws, "a1", cfg, apply=True, cap=0.5)
    assert not aws.objects
    aws.objects.update(bucket=True, tagset={"TagSet": [{"Key": "Study", "Value": "other"}]})
    with pytest.raises(ValueError, match="without the expected"):
        p.provision(aws, "a1", cfg, apply=True)
    assert set(aws.objects) == {"bucket", "tagset"}


def test_alternate_templates_use_only_eligible_same_vpc_subnets_and_preserve_base():
    base_aws = FakeAws()
    primary = {**base_aws.subnet, "DefaultForAz": True}
    def subnet(zone, name, **changes):
        return {**primary, "AvailabilityZone": zone, "SubnetId": name, **changes}
    alternate = subnet("us-east-2b", "subnet-b")
    candidates = [primary, alternate, subnet("us-east-2b", "subnet-b2"),
                  subnet("us-east-2c", "subnet-c-private", DefaultForAz=False),
                  subnet("us-east-2d", "subnet-d-other", VpcId="vpc-other"),
                  subnet("us-east-2e", "subnet-e-full", AvailableIpAddressCount=0),
                  subnet("us-east-2f", "subnet-f-no-offering")]
    base = {"lane":"a3", "region":base_aws.region, "launch_template":"lt-a", "template_version":"1",
            "source_sha256":"frozen", "s3_workspace":"s3://b/study"}
    report = {"subnet":primary["SubnetId"]}
    original = p.template_spec(base_aws.image, "profile", primary, "sg-1", 100)
    versions = {"lt-a": original}
    templates = {}
    def aws(service, op, *args):
        get = lambda flag: args[args.index(flag) + 1]
        if op == "describe-launch-template-versions":
            assert get("--versions") == "1"
            return {"LaunchTemplateVersions": [{"LaunchTemplateData": versions[get("--launch-template-id")]}]}
        if op == "describe-subnets":
            if "--subnet-ids" in args:
                return {"Subnets": [s for s in candidates if s["SubnetId"] == get("--subnet-ids")]}
            assert "Name=vpc-id,Values=vpc-1" in args and "Name=default-for-az,Values=true" in args
            return {"Subnets": candidates}
        if op == "describe-instance-type-offerings":
            return {"InstanceTypeOfferings": [{"Location":"us-east-2" + a} for a in "abcde"]}
        if op == "describe-launch-templates":
            name = get("--filters").split("Values=")[1]
            return {"LaunchTemplates": [templates[name]] if name in templates else []}
        if op == "create-launch-template":
            name = get("--launch-template-name")
            assert name == "lag-window-v1-a3-us-east-2-subnet-b"
            assert name not in templates
            templates[name] = {"LaunchTemplateId":"lt-b", "Tags":json.loads(get("--tag-specifications"))[0]["Tags"]}
            versions["lt-b"] = json.loads(get("--launch-template-data"))
            return {"LaunchTemplate": templates[name]}
        assert op == "describe-route-tables"
        return base_aws(service, op, *args)

    aws.region = base_aws.region
    (result,) = list(p.a3_zone_configs(aws, base, report))
    assert result == {**base, "launch_template":"lt-b", "availability_zone":"us-east-2b", "subnet":"subnet-b"}
    assert versions["lt-a"] == p.template_spec(base_aws.image, "profile", primary, "sg-1", 100)
    assert versions["lt-b"] == p.template_spec(base_aws.image, "profile", alternate, "sg-1", 100)
    assert list(p.a3_zone_configs(aws, base, report, requested="subnet-b")) == [result]
    versions["lt-b"]["ImageId"] = "different-image"
    with pytest.raises(ValueError, match="differs"):
        list(p.a3_zone_configs(aws, base, report))
    next(iter(templates.values()))["Tags"].clear()
    with pytest.raises(ValueError, match="expected study/lane tags"):
        list(p.a3_zone_configs(aws, base, report))
