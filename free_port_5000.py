import os
import re
import subprocess
import sys
import time

# Function to check if port 5000 is in use and get its PID
def get_pid_using_port():
    try:
        # Run netstat command to find processes using port 5000
        result = subprocess.run(
            ['netstat', '-ano'], 
            capture_output=True, 
            text=True, 
            shell=True
        )
        
        # Search for the port in the output
        matches = re.finditer(r':5000\s+.*?(\d+)$', result.stdout, re.MULTILINE)
        pids = []
        
        for match in matches:
            pid = match.group(1)
            if pid not in pids:
                pids.append(pid)
                
        return pids
    except Exception as e:
        print(f"Error checking port: {e}")
        return []

# Function to kill a process by PID
def kill_process(pid):
    try:
        print(f"Attempting to kill process with PID: {pid}")
        subprocess.run(
            ['taskkill', '/F', '/PID', pid], 
            capture_output=True, 
            text=True
        )
        return True
    except Exception as e:
        print(f"Failed to kill process {pid}: {e}")
        return False

# Main function
def main():
    print("==== PORT 5000 PROCESS KILLER ====")
    print("Checking if port 5000 is in use...")
    
    # Get PIDs using port 5000
    pids = get_pid_using_port()
    
    if not pids:
        print("Port 5000 is not currently in use.")
        input("Press Enter to exit...")
        return
    
    print(f"Found {len(pids)} process(es) using port 5000: {', '.join(pids)}")
    
    # Try to kill each process
    success = False
    for pid in pids:
        if kill_process(pid):
            print(f"Successfully killed process {pid}")
            success = True
        else:
            print(f"Failed to kill process {pid}")
    
    # Verify if port is now free
    time.sleep(1)
    remaining_pids = get_pid_using_port()
    
    if not remaining_pids:
        print("\nSUCCESS: Port 5000 is now free!")
    else:
        print(f"\nPort 5000 is still in use by: {', '.join(remaining_pids)}")
        print("\nManual Steps to Stop the Process:")
        print("1. Press Ctrl+Shift+Esc to open Task Manager")
        print("2. Go to the 'Details' tab")
        print(f"3. Find the process with PID: {', '.join(remaining_pids)}")
        print("4. Right-click and select 'End task'")
    
    input("Press Enter to exit...")

if __name__ == "__main__":
    main()