# AWS cost and active resources

**$19.05 in pre-credit usage. Net reported cost rounded to $0.00.** AWS Cost Explorer returned one linked account (ending in 3583) for November 28 through December 1, 2026. The figures cover all services in that account across those four UTC billing days. The December 1 result was still estimated when queried on December 1 at 8:09 p.m. Eastern (December 2 at 01:09 UTC). Later usage or credits can change the total.

## Cost Explorer results (USD)

| AWS service | Usage before credits | Credits | Net |
|---|---:|---:|---:|
| Amazon Elastic Compute Cloud - Compute | 18.735912027 | -18.735912002 | 0.000000025 |
| EC2 - Other | 0.2151407851 | -0.2150648168 | 0.0000759683 |
| Amazon Virtual Private Cloud | 0.094780555 | -0.094780555 | 0 |
| Amazon Simple Storage Service | 0.0010634 | -0.0010634 | 0 |
| AWS Secrets Manager | 0.00001 | -0.00001 | 0 |
| AWS Data Transfer | 0 | -0.0000759956 | -0.0000759956 |
| AWS Glue | 0 | 0 | 0 |
| AWS Key Management Service | 0 | 0 | 0 |
| Amazon Simple Notification Service | 0 | 0 | 0 |
| Amazon Simple Queue Service | 0 | 0 | 0 |
| **Total** | **19.0469067671** | **-19.0469067694** | **-0.0000000023** |

The daily grouped totals reconcile exactly to a second, ungrouped Cost Explorer query. The only charge types returned were Usage and Credit. No refund, tax, support-plan or fee charges appeared. The sub-cent residual after credits rounds to zero. Cost Explorer returned `Estimated=false` for November 28–30 and `Estimated=true` for December 1. The post-credit figure is the net usage reported at query time. The final December invoice was unavailable.

The us-east-2 `USE2-BoxUsage:g5.xlarge` line accounted for 18.624167 instance-hours and $18.735912002. The gp3 volume line in EC2 – Other accounted for 2.6883101854 GB-months and $0.2150648146. Both amounts are already included in the service totals.

The cost query used AWS Cost Explorer `GetCostAndUsage` in us-east-1 with `Start=2026-11-28`, exclusive `End=2026-12-02`, daily `UnblendedCost`, grouped by `SERVICE` and `RECORD_TYPE`. A second breakdown by `USAGE_TYPE` with `RECORD_TYPE=Usage` identified the EC2 compute and gp3 lines. [GetCostAndUsage API](https://docs.aws.amazon.com/aws-cost-management/latest/APIReference/API_GetCostAndUsage.html)

## EC2 and EBS inventory

All 17 enabled commercial regions returned zero EC2 instances and zero EBS volumes. The inventory ran December 2, 2026, 01:09:13–01:09:20 UTC. The calls included all instance and volume states. There were no resource IDs, states or attachments to list.

| Region coverage | Instances returned | Volumes returned |
|---|---:|---:|
| us-east-2 (Ohio) | 0 | 0 |
| Other 16 enabled regions | 0 | 0 |

The other enabled regions were `ap-northeast-1`, `ap-northeast-2`, `ap-northeast-3`, `ap-south-1`, `ap-southeast-1`, `ap-southeast-2`, `ca-central-1`, `eu-central-1`, `eu-north-1`, `eu-west-1`, `eu-west-2`, `eu-west-3`, `sa-east-1`, `us-east-1`, `us-west-1`, `us-west-2`.

`DescribeRegions(AllRegions=true)` identified 17 enabled regions and 17 regions with status `not-opted-in`. Each inventory query used `DescribeInstances` or `DescribeVolumes` with automatic pagination enabled and no resource filters. [EC2 region status](https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_DescribeRegions.html) · [Instances](https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_DescribeInstances.html) · [Volumes](https://docs.aws.amazon.com/AWSEC2/latest/APIReference/API_DescribeVolumes.html)
