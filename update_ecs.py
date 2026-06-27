#!/usr/bin/env python3
"""Update ECS service to deploy new image."""

import subprocess
import boto3
import json
import sys

try:
    # Create ECS client
    ecs = boto3.client('ecs', region_name='us-east-1')
    
    cluster_name = 'fieldops-cluster'
    service_name = 'amara-api-service'
    
    print(f"Updating ECS service: {service_name} in cluster: {cluster_name}")
    
    # Force new deployment
    response = ecs.update_service(
        cluster=cluster_name,
        service=service_name,
        forceNewDeployment=True
    )
    
    print(f"✓ Service update initiated")
    print(f"  Deployment ID: {response['service']['deployments'][0]['id']}")
    print(f"  Status: {response['service']['status']}")
    print(f"  Running count: {response['service']['runningCount']}")
    
    print("\nWaiting for deployment to stabilize...")
    
    # Wait for deployment to complete
    waiter = ecs.get_waiter('services_stable')
    waiter.wait(
        cluster=cluster_name,
        services=[service_name],
        WaiterConfig={'Delay': 10, 'MaxAttempts': 30}  # 5 minutes max
    )
    
    print("✓ Deployment completed and service is stable")
    
    # Get updated service info
    response = ecs.describe_services(
        cluster=cluster_name,
        services=[service_name]
    )
    
    service = response['services'][0]
    print(f"\n✓ Service Status:")
    print(f"  Service Name: {service['serviceName']}")
    print(f"  Status: {service['status']}")
    print(f"  Running Count: {service['runningCount']}")
    print(f"  Desired Count: {service['desiredCount']}")
    print(f"  Deployments: {len(service['deployments'])}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
