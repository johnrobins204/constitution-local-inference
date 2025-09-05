def quick_check(data):
    """
    Perform quick checks on the provided data.

    Parameters:
    data (dict): The data to be checked.

    Returns:
    bool: True if all checks pass, False otherwise.
    """
    # Check if required keys are present
    required_keys = ['principle_id', 'description', 'importance']
    for key in required_keys:
        if key not in data:
            print(f"Missing required key: {key}")
            return False

    # Check if values are of expected types
    if not isinstance(data['principle_id'], str):
        print("principle_id should be a string.")
        return False
    if not isinstance(data['description'], str):
        print("description should be a string.")
        return False
    if not isinstance(data['importance'], (int, float)):
        print("importance should be a number.")
        return False

    return True

if __name__ == "__main__":
    # Example usage
    sample_data = {
        "principle_id": "sl_01",
        "description": "Separation of powers.",
        "importance": 10
    }
    
    if quick_check(sample_data):
        print("Data is valid.")
    else:
        print("Data is invalid.")