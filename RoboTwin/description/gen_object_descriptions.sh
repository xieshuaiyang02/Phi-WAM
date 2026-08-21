#!/bin/bash

# Read the input arguments
object_name=${1}
object_id=${2}

# Check that the required argument was provided
if [ -z "$object_name" ]; then
    echo "Error: object_name is required."
    echo "Usage: $0 <object_name> [object_id]"
    exit 1
fi

# Check whether object_id is empty
if [ -z "$object_id" ]; then
    # If object_id is empty, omit the optional index argument
    python utils/generate_object_description.py "$object_name" 
else
    # Otherwise, pass object_id as the index
    python utils/generate_object_description.py "$object_name" --index "$object_id"
fi
