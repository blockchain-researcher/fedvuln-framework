"""
Generate synthetic smart contract data for testing FedVuln.

Creates minimal valid .sol files and labels.csv for smoke testing.
"""

import os
from pathlib import Path
import pandas as pd


SAFE_CONTRACT_TEMPLATE = '''
pragma solidity ^0.8.0;

contract SafeContract{idx} {{
    address public owner;
    uint256 public value;
    
    constructor() {{
        owner = msg.sender;
        value = 0;
    }}
    
    function setValue(uint256 _value) public {{
        require(msg.sender == owner, "Not owner");
        value = _value;
    }}
    
    function getValue() public view returns (uint256) {{
        return value;
    }}
}}
'''

VULNERABLE_CONTRACT_TEMPLATE = '''
pragma solidity ^0.8.0;

contract VulnerableContract{idx} {{
    mapping(address => uint256) public balances;
    
    function deposit() public payable {{
        balances[msg.sender] += msg.value;
    }}
    
    function withdraw(uint256 _amount) public {{
        require(balances[msg.sender] >= _amount);
        
        (bool success, ) = msg.sender.call{{value: _amount}}("");
        require(success);
        
        balances[msg.sender] -= _amount;
    }}
    
    function getBalance() public view returns (uint256) {{
        return balances[msg.sender];
    }}
}}
'''


def generate_test_dataset(output_dir: str, num_safe: int = 10, num_vulnerable: int = 10):
    """
    Generate synthetic test dataset.
    
    Args:
        output_dir: Directory to save contracts
        num_safe: Number of safe contracts
        num_vulnerable: Number of vulnerable contracts
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating test dataset in {output_dir}...")
    
    labels_data = []
    
    for i in range(num_safe):
        contract_name = f"safe_contract_{i}.sol"
        contract_path = output_path / contract_name
        
        with open(contract_path, 'w') as f:
            f.write(SAFE_CONTRACT_TEMPLATE.format(idx=i))
        
        labels_data.append({'contract': contract_name, 'label': 0})
        print(f"  Created {contract_name} (label: 0 - safe)")
    
    for i in range(num_vulnerable):
        contract_name = f"vulnerable_contract_{i}.sol"
        contract_path = output_path / contract_name
        
        with open(contract_path, 'w') as f:
            f.write(VULNERABLE_CONTRACT_TEMPLATE.format(idx=i))
        
        labels_data.append({'contract': contract_name, 'label': 1})
        print(f"  Created {contract_name} (label: 1 - vulnerable)")
    
    labels_df = pd.DataFrame(labels_data)
    labels_path = output_path / 'labels.csv'
    labels_df.to_csv(labels_path, index=False)
    
    print(f"\nGenerated {len(labels_data)} contracts:")
    print(f"  Safe: {num_safe}")
    print(f"  Vulnerable: {num_vulnerable}")
    print(f"  Labels file: {labels_path}")
    print(f"\nDataset ready for testing!")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate synthetic test data')
    parser.add_argument('--output-dir', type=str, default='./datasets/contracts',
                       help='Output directory for contracts')
    parser.add_argument('--num-safe', type=int, default=10,
                       help='Number of safe contracts')
    parser.add_argument('--num-vulnerable', type=int, default=10,
                       help='Number of vulnerable contracts')
    
    args = parser.parse_args()
    
    generate_test_dataset(args.output_dir, args.num_safe, args.num_vulnerable)


if __name__ == '__main__':
    main()



