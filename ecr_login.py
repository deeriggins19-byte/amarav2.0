#!/usr/bin/env python3
"""ECR authentication and Docker image push script."""

import subprocess
import boto3
import base64
import sys

try:
    # Create ECR client
    client = boto3.client('ecr', region_name='us-east-1')
    
    # Get authorization token
    response = client.get_authorization_token()
    auth_data = response['authorizationData'][0]
    
    # Decode token
    token = base64.b64decode(auth_data['authorizationToken']).decode().split(':')
    username, password = token[0], token[1]
    registry = auth_data['proxyEndpoint'].replace('https://', '')
    
    print(f"Logging in to ECR registry: {registry}")
    
    # Login to docker using stdin
    result = subprocess.run(
        ['docker', 'login', '-u', username, '--password-stdin', registry],
        input=password,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        print(f"Error logging in: {result.stderr}")
        sys.exit(1)
    
    print("✓ Successfully authenticated with ECR")
    
    # Push images
    images = [
        "103948936784.dkr.ecr.us-east-1.amazonaws.com/amara-api:latest",
    ]
    
    for image in images:
        print(f"\nPushing {image}...")
        push_result = subprocess.run(f"docker push {image}", shell=True, capture_output=True, text=True)
        if push_result.returncode != 0:
            print(f"Error pushing {image}: {push_result.stderr}")
            sys.exit(1)
        print(f"✓ Successfully pushed {image}")
    
    print("\n✓ All images pushed successfully!")
    
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
