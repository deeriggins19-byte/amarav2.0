#!/usr/bin/env python3
"""Check ECS application logs."""

import boto3
from datetime import datetime, timedelta

try:
    logs = boto3.client('logs', region_name='us-east-1')
    
    log_group = '/ecs/amara-api'
    
    # Get logs from last 5 minutes
    start_time = int((datetime.now() - timedelta(minutes=5)).timestamp() * 1000)
    end_time = int(datetime.now().timestamp() * 1000)
    
    print(f"Checking logs from {log_group}...\n")
    
    response = logs.filter_log_events(
        logGroupName=log_group,
        startTime=start_time,
        endTime=end_time,
        limit=50
    )
    
    if response['events']:
        for event in response['events']:
            timestamp = datetime.fromtimestamp(event['timestamp'] / 1000)
            message = event['message'].strip()
            print(f"[{timestamp}] {message}")
    else:
        print("No log events found in the last 5 minutes")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
