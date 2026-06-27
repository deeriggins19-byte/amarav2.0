#!/usr/bin/env python3
"""Invalidate CloudFront cache."""

import boto3

try:
    cf = boto3.client('cloudfront', region_name='us-east-1')
    
    distribution_id = 'E1O63NPE8D2PAK'
    
    print(f"Invalidating CloudFront cache for distribution {distribution_id}...")
    
    # Create invalidation for root and download paths
    response = cf.create_invalidation(
        DistributionId=distribution_id,
        InvalidationBatch={
            'Paths': {
                'Quantity': 2,
                'Items': ['/', '/download']
            },
            'CallerReference': str(int(__import__('time').time()))
        }
    )
    
    invalidation_id = response['Invalidation']['Id']
    status = response['Invalidation']['Status']
    
    print(f"✓ Invalidation created")
    print(f"  Invalidation ID: {invalidation_id}")
    print(f"  Status: {status}")
    print(f"\nWaiting for invalidation to complete...")
    
    # Wait for invalidation to complete
    waiter = cf.get_waiter('invalidation_completed')
    waiter.wait(
        DistributionId=distribution_id,
        Id=invalidation_id,
        WaiterConfig={'Delay': 2, 'MaxAttempts': 30}
    )
    
    print("✓ CloudFront cache invalidated successfully")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
