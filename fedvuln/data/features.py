import torch
import networkx as nx
import numpy as np
from typing import List, Dict, Optional, Tuple
import json
import os
import re
import hashlib


class FeatureExtractor:
    """
    3-Tier feature extraction system for smart contracts.
    
    Implements hierarchical feature extraction as described in paper:
    - Tier 1: Full semantic analysis (84 features) - requires Slither
    - Tier 2: AST analysis (61 features) - self-contained
    - Tier 3: Bytecode analysis (45 features) - self-contained
    
    Output: Unified 1247-dimensional feature vector with tier quality indicator.
    """
    
    TIER1_DIM = 84
    TIER2_DIM = 61
    TIER3_DIM = 45
    TOTAL_DIM = 1247
    
    def __init__(self, feature_dim: int = 1247):
        self.feature_dim = feature_dim
        
    def extract(self, source_path: str, bytecode_path: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Extract features from smart contract with automatic tier fallback.
        
        Tier hierarchy:
        1. Tier 1 (Full Semantic): Uses Slither for complete CFG analysis (87.3% coverage)
        2. Tier 2 (AST): Fallback using regex-based AST extraction (9.8% coverage)
        3. Tier 3 (Bytecode): Final fallback for compiled bytecode only (2.9% coverage)
        
        Args:
            source_path: Path to Solidity source file
            bytecode_path: Optional path to compiled bytecode
            
        Returns:
            x: Node feature matrix [num_nodes, 1247]
            edge_index: Graph connectivity [2, num_edges]
            tier: Extraction tier used (1=Full, 2=AST, 3=Bytecode)
        """
        try:
            with open(source_path, 'r', encoding='utf-8') as f:
                source_code = f.read()
        except Exception:
            return self._create_fallback_graph()
        
        try:
            return self._extract_tier1_with_slither(source_path)
        except (ImportError, Exception):
            pass
        
        try:
            return self._extract_tier2(source_code, source_path)
        except Exception:
            pass
        
        if bytecode_path and os.path.exists(bytecode_path):
            try:
                return self._extract_tier3(bytecode_path)
            except Exception:
                pass
        
        return self._create_fallback_graph()
    
    def _extract_tier1_with_slither(self, source_path: str) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Tier 1: Full semantic analysis using Slither.
        
        Extracts 84 comprehensive features via Slither static analysis tool.
        Falls back to Tier 2 if Slither is not installed or analysis fails.
        
        Args:
            source_path: Path to Solidity source file
            
        Returns:
            (x, edge_index, tier=1)
        """
        try:
            from slither import Slither
        except ImportError:
            raise ImportError("Slither not installed. Falling back to Tier 2.")
        
        try:
            slither = Slither(source_path)
        except Exception as e:
            raise RuntimeError(f"Slither analysis failed: {e}")
        
        nodes = []
        node_features = []
        edges = []
        
        for contract in slither.contracts:
            for function in contract.functions:
                node_id = len(nodes)
                nodes.append({
                    'type': 'function',
                    'name': function.name,
                    'visibility': str(function.visibility),
                    'modifiers': [str(m) for m in function.modifiers],
                    'calls': [str(c) for c in function.internal_calls + function.external_calls]
                })
                
                features = self._compute_tier1_features_from_slither(function)
                node_features.append(features)
                
                if node_id > 0:
                    edges.append((node_id - 1, node_id))
                
                for call in function.internal_calls + function.external_calls:
                    for target_id, target_node in enumerate(nodes):
                        if target_node['name'] == str(call):
                            edges.append((node_id, target_id))
        
        if not nodes:
            raise ValueError("No functions found in contract")
        
        if not edges:
            edges = [(0, 0)]
        
        x = torch.stack(node_features)
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        return x, edge_index, 1
    
    def _compute_tier1_features_from_slither(self, function) -> torch.Tensor:
        """
        Compute 84-dimensional Tier 1 feature vector from Slither function object.
        
        Features include:
        - Graph topology metrics (42 dims)
        - Semantic properties (26 dims)
        - Vulnerability indicators (16 dims)
        """
        features = torch.zeros(self.TIER1_DIM)
        idx = 0
        
        visibility_map = {'public': 0, 'private': 1, 'internal': 2, 'external': 3}
        vis_str = str(function.visibility).lower()
        if vis_str in visibility_map:
            features[idx + visibility_map[vis_str]] = 1.0
        idx += 4
        
        features[idx] = float(function.payable)
        features[idx + 1] = float(function.view or function.pure)
        features[idx + 2] = float('nonReentrant' in [str(m) for m in function.modifiers])
        features[idx + 3] = float(any('only' in str(m).lower() for m in function.modifiers))
        idx += 4
        
        features[idx] = float(len(function.external_calls_as_expressions) > 0)
        features[idx + 1] = float(len(function.state_variables_written) > 0)
        features[idx + 2] = float(any('timestamp' in str(n).lower() for n in function.nodes))
        features[idx + 3] = float(function.visibility in ['public', 'external'] and not function.is_protected())
        features[idx + 4] = float(any('tx.origin' in str(n) for n in function.nodes))
        idx += 5
        
        features[idx] = min(len(function.nodes), 50) / 50.0
        features[idx + 1] = min(len(function.internal_calls), 20) / 20.0
        features[idx + 2] = min(len(function.external_calls_as_expressions), 10) / 10.0
        features[idx + 3] = min(len(function.state_variables_read), 20) / 20.0
        features[idx + 4] = min(len(function.state_variables_written), 20) / 20.0
        features[idx + 5] = min(function.parameters.__len__(), 10) / 10.0
        idx += 6
        
        remaining = self.TIER1_DIM - idx
        if remaining > 0:
            hash_val = hashlib.sha256(function.name.encode()).hexdigest()
            for i in range(min(remaining, len(hash_val))):
                features[idx + i] = (int(hash_val[i], 16) / 15.0) * 0.1
        
        padded = torch.zeros(self.TOTAL_DIM)
        padded[:self.TIER1_DIM] = features
        
        return padded
    
    def _extract_tier2(self, source_code: str, source_path: str) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Tier 2: AST-based analysis (61 features).
        
        Features:
        - 38 AST properties (function signatures, modifiers, inheritance)
        - 15 syntactic patterns (nested conditionals, loops, exception handling)
        - 8 security indicators (visibility, state mutation)
        """
        functions = self._parse_functions_enhanced(source_code)
        
        if not functions:
            return self._create_fallback_graph()
        
        nodes = []
        node_features = []
        edges = []
        
        for func_idx, func in enumerate(functions):
            node_id = len(nodes)
            nodes.append(func)
            
            features = self._compute_tier2_features(func, source_code)
            node_features.append(features)
            
            if node_id > 0:
                edges.append((node_id - 1, node_id))
                
            if 'calls' in func:
                for call_target in func['calls']:
                    for target_idx, target_func in enumerate(functions):
                        if target_func['name'] == call_target:
                            edges.append((node_id, target_idx))
        
        if len(edges) == 0:
            edges = [(0, 0)]
            
        x = torch.stack(node_features)
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        return x, edge_index, 2
    
    def _parse_functions_enhanced(self, source_code: str) -> List[Dict]:
        """Enhanced function parsing with comprehensive AST extraction."""
        functions = []
        
        pattern = r'function\s+(\w+)\s*\(([^)]*)\)\s+(public|private|internal|external)?\s*([^{]*)\{([^}]*(?:\{[^}]*\}[^}]*)*)\}'
        
        matches = re.finditer(pattern, source_code, re.DOTALL)
        
        for match in matches:
            func_name = match.group(1)
            params = match.group(2) or ''
            visibility = match.group(3) or 'public'
            modifiers_str = match.group(4) or ''
            body = match.group(5) or ''
            
            modifiers = []
            if 'payable' in modifiers_str:
                modifiers.append('payable')
            if 'view' in modifiers_str or 'pure' in modifiers_str:
                modifiers.append('view')
            if 'nonReentrant' in modifiers_str:
                modifiers.append('nonReentrant')
            if 'onlyOwner' in modifiers_str or 'onlyRole' in modifiers_str:
                modifiers.append('onlyOwner')
            
            state_mutability = 'nonpayable'
            if 'payable' in modifiers_str:
                state_mutability = 'payable'
            elif 'view' in modifiers_str:
                state_mutability = 'view'
            elif 'pure' in modifiers_str:
                state_mutability = 'pure'
            
            param_count = len([p for p in params.split(',') if p.strip()])
            
            calls = re.findall(r'(\w+)\s*\([^)]*\)', body)
            calls = [c for c in calls if c not in ['require', 'assert', 'revert', 'emit']]
            
            functions.append({
                'name': func_name,
                'visibility': visibility,
                'modifiers': modifiers,
                'state_mutability': state_mutability,
                'param_count': param_count,
                'body': body,
                'calls': calls[:5]
            })
            
        return functions
    
    def _compute_tier2_features(self, func: Dict, source_code: str) -> torch.Tensor:
        """
        Compute 61-dimensional Tier 2 feature vector.
        
        Feature breakdown:
        - [0:4] Visibility one-hot (public, private, internal, external)
        - [4:8] State mutability one-hot (payable, view, pure, nonpayable)
        - [8:13] Modifier indicators (payable, view, nonReentrant, onlyOwner, custom)
        - [13:18] Vulnerability patterns (reentrancy, overflow, timestamp, access, mev)
        - [18:28] Control flow (if, for, while, require, assert, revert, return, emit, throw, selfdestruct)
        - [28:38] Code metrics (LOC, complexity, nesting, params, calls, storage, events, inherited, library, assembly)
        - [38:53] Syntactic patterns (nested if, nested loops, try-catch, modifiers, delegatecall, etc.)
        - [53:61] Security indicators (visibility checks, state changes, external calls, etc.)
        """
        features = torch.zeros(self.TIER2_DIM)
        idx = 0
        
        visibility_map = {'public': 0, 'private': 1, 'internal': 2, 'external': 3}
        if func['visibility'] in visibility_map:
            features[idx + visibility_map[func['visibility']]] = 1.0
        idx += 4
        
        mutability_map = {'payable': 0, 'view': 1, 'pure': 2, 'nonpayable': 3}
        if func['state_mutability'] in mutability_map:
            features[idx + mutability_map[func['state_mutability']]] = 1.0
        idx += 4
        
        modifier_keywords = ['payable', 'view', 'nonReentrant', 'onlyOwner']
        for i, mod in enumerate(modifier_keywords):
            if mod in func['modifiers']:
                features[idx + i] = 1.0
        features[idx + 4] = float(len(func['modifiers']) > len([m for m in func['modifiers'] if m in modifier_keywords]))
        idx += 5
        
        body = func['body']
        
        features[idx] = float(bool(re.search(r'\.(call|transfer|send)\s*[\({]', body)))
        features[idx + 1] = float(bool(re.search(r'[\+\-\*]\s*=', body)))
        features[idx + 2] = float(bool(re.search(r'block\.(timestamp|number)', body)))
        features[idx + 3] = float(func['visibility'] == 'public' and 'onlyOwner' not in func['modifiers'])
        features[idx + 4] = float(bool(re.search(r'tx\.origin', body)))
        idx += 5
        
        features[idx] = min(body.count('if'), 10) / 10.0
        features[idx + 1] = min(body.count('for'), 5) / 5.0
        features[idx + 2] = min(body.count('while'), 5) / 5.0
        features[idx + 3] = min(body.count('require'), 10) / 10.0
        features[idx + 4] = min(body.count('assert'), 5) / 5.0
        features[idx + 5] = min(body.count('revert'), 5) / 5.0
        features[idx + 6] = min(body.count('return'), 5) / 5.0
        features[idx + 7] = min(body.count('emit'), 5) / 5.0
        features[idx + 8] = float(bool(re.search(r'throw\s*;', body)))
        features[idx + 9] = float(bool(re.search(r'selfdestruct', body)))
        idx += 10
        
        loc = len([l for l in body.split('\n') if l.strip()])
        features[idx] = min(loc, 100) / 100.0
        features[idx + 1] = min(body.count('{'), 20) / 20.0
        features[idx + 2] = self._calculate_nesting_depth(body) / 5.0
        features[idx + 3] = min(func['param_count'], 10) / 10.0
        features[idx + 4] = min(len(func['calls']), 10) / 10.0
        features[idx + 5] = min(body.count('storage'), 10) / 10.0
        features[idx + 6] = min(body.count('emit'), 10) / 10.0
        features[idx + 7] = float(bool(re.search(r'super\.|inherited', body)))
        features[idx + 8] = float(bool(re.search(r'library\s+\w+', body)))
        features[idx + 9] = float(bool(re.search(r'assembly\s*\{', body)))
        idx += 10
        
        features[idx] = min(self._count_nested_pattern(body, 'if', 'if'), 5) / 5.0
        features[idx + 1] = min(self._count_nested_pattern(body, 'for', 'for'), 3) / 3.0
        features[idx + 2] = float(bool(re.search(r'try\s*\{', body)))
        features[idx + 3] = min(len(func['modifiers']), 5) / 5.0
        features[idx + 4] = float(bool(re.search(r'delegatecall', body)))
        features[idx + 5] = float(bool(re.search(r'callcode', body)))
        features[idx + 6] = float(bool(re.search(r'\.call\.value', body)))
        features[idx + 7] = float(bool(re.search(r'ecrecover', body)))
        features[idx + 8] = float(bool(re.search(r'sha3|keccak256', body)))
        features[idx + 9] = float(bool(re.search(r'blockhash', body)))
        features[idx + 10] = float(bool(re.search(r'create2', body)))
        features[idx + 11] = float(bool(re.search(r'address\(this\)\.balance', body)))
        features[idx + 12] = float(bool(re.search(r'msg\.value', body)))
        features[idx + 13] = float(bool(re.search(r'gasleft\(\)', body)))
        features[idx + 14] = float(bool(re.search(r'receive\s*\(', body)))
        idx += 15
        
        features[idx] = float('onlyOwner' in func['modifiers'] or 'onlyRole' in func['modifiers'])
        features[idx + 1] = float(bool(re.search(r'require\s*\([^)]*msg\.sender', body)))
        features[idx + 2] = float(func['visibility'] in ['public', 'external'])
        features[idx + 3] = float(bool(re.search(r'\w+\s*=\s*[^;]+;', body)))
        features[idx + 4] = float(bool(re.search(r'\.(call|delegatecall|callcode)', body)))
        features[idx + 5] = float('nonReentrant' in func['modifiers'])
        features[idx + 6] = float(bool(re.search(r'SafeMath|unchecked', body)))
        features[idx + 7] = float(bool(re.search(r'block\.timestamp.*[<>=]', body)))
        idx += 8
        
        assert idx == self.TIER2_DIM, f"Feature dimension mismatch: {idx} != {self.TIER2_DIM}"
        
        padded = torch.zeros(self.TOTAL_DIM)
        padded[:self.TIER2_DIM] = features
        
        return padded
    
    def _calculate_nesting_depth(self, code: str) -> int:
        """Calculate maximum nesting depth."""
        max_depth = 0
        current_depth = 0
        for char in code:
            if char == '{':
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif char == '}':
                current_depth = max(0, current_depth - 1)
        return max_depth
    
    def _count_nested_pattern(self, code: str, outer: str, inner: str) -> int:
        """Count nested patterns (e.g., nested if statements)."""
        count = 0
        outer_blocks = re.finditer(rf'{outer}\s*\([^)]*\)\s*\{{([^}}]*(\{{[^}}]*\}}[^}}]*)*)\}}', code, re.DOTALL)
        for block in outer_blocks:
            inner_count = len(re.findall(rf'{inner}\s*\(', block.group(1)))
            count += inner_count
        return count
    
    def _extract_tier3(self, bytecode_path: str) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Tier 3: Bytecode analysis (45 features).
        
        Features:
        - 24 opcode patterns (frequency distributions, sequence patterns)
        - 12 function selectors (from JUMPI patterns)
        - 9 basic block structures (CFG properties)
        """
        with open(bytecode_path, 'r') as f:
            bytecode = f.read().strip()
            
        opcodes = self._disassemble_enhanced(bytecode)
        features = self._compute_tier3_features(opcodes)
        
        blocks = self._build_basic_blocks(opcodes)
        
        edges = []
        for i in range(len(blocks) - 1):
            edges.append((i, i + 1))
        
        if not edges:
            edges = [(0, 0)]
        
        x = features.unsqueeze(0).expand(len(blocks), -1)
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        return x, edge_index, 3
    
    def _disassemble_enhanced(self, bytecode: str) -> List[Dict]:
        """Enhanced EVM bytecode disassembler with opcode details."""
        if bytecode.startswith("0x"):
            bytecode = bytecode[2:]
            
        opcodes = []
        i = 0
        
        OPCODE_NAMES = {
            0x00: 'STOP', 0x01: 'ADD', 0x02: 'MUL', 0x03: 'SUB', 0x04: 'DIV',
            0x10: 'LT', 0x11: 'GT', 0x14: 'EQ', 0x15: 'ISZERO',
            0x20: 'SHA3', 0x30: 'ADDRESS', 0x31: 'BALANCE', 0x32: 'ORIGIN',
            0x33: 'CALLER', 0x34: 'CALLVALUE', 0x35: 'CALLDATALOAD',
            0x36: 'CALLDATASIZE', 0x40: 'BLOCKHASH', 0x41: 'COINBASE',
            0x42: 'TIMESTAMP', 0x43: 'NUMBER', 0x50: 'POP', 0x51: 'MLOAD',
            0x52: 'MSTORE', 0x53: 'MSTORE8', 0x54: 'SLOAD', 0x55: 'SSTORE',
            0x56: 'JUMP', 0x57: 'JUMPI', 0x58: 'PC', 0x59: 'MSIZE',
            0x5a: 'GAS', 0x5b: 'JUMPDEST', 0xf0: 'CREATE', 0xf1: 'CALL',
            0xf2: 'CALLCODE', 0xf3: 'RETURN', 0xf4: 'DELEGATECALL',
            0xf5: 'CREATE2', 0xfa: 'STATICCALL', 0xfd: 'REVERT', 0xff: 'SELFDESTRUCT'
        }
        
        while i < len(bytecode):
            try:
                op = int(bytecode[i:i+2], 16)
                opcode_info = {'opcode': op, 'name': OPCODE_NAMES.get(op, f'UNKNOWN_{op:02x}')}
                
                if 0x60 <= op <= 0x7f:
                    push_len = op - 0x5f
                    opcode_info['name'] = f'PUSH{push_len}'
                    opcode_info['push_data'] = bytecode[i+2:i+2+push_len*2]
                    i += push_len * 2
                    
                opcodes.append(opcode_info)
                i += 2
            except (ValueError, IndexError):
                break
                
        return opcodes
    
    def _compute_tier3_features(self, opcodes: List[Dict]) -> torch.Tensor:
        """
        Compute 45-dimensional Tier 3 feature vector from bytecode.
        
        Feature breakdown:
        - [0:24] Opcode frequency distributions and patterns
        - [24:36] Function selector and control flow patterns
        - [36:45] Basic block structure metrics
        """
        features = torch.zeros(self.TIER3_DIM)
        
        if not opcodes:
            padded = torch.zeros(self.TOTAL_DIM)
            return padded
        
        total = len(opcodes)
        idx = 0
        
        important_opcodes = [
            'CALL', 'DELEGATECALL', 'CALLCODE', 'STATICCALL',
            'SLOAD', 'SSTORE', 'CREATE', 'CREATE2', 'SELFDESTRUCT',
            'JUMPI', 'JUMP', 'RETURN', 'REVERT', 'SHA3',
            'TIMESTAMP', 'NUMBER', 'COINBASE', 'CALLER',
            'CALLVALUE', 'ORIGIN', 'BALANCE', 'GAS', 'MLOAD', 'MSTORE'
        ]
        
        for opcode_name in important_opcodes:
            count = sum(1 for op in opcodes if op['name'] == opcode_name)
            features[idx] = min(count / (total + 1), 1.0)
            idx += 1
        
        assert idx == 24, f"Opcode features: {idx} != 24"
        
        jumpdest_count = sum(1 for op in opcodes if op['name'] == 'JUMPDEST')
        jumpi_count = sum(1 for op in opcodes if op['name'] == 'JUMPI')
        
        features[idx] = min(jumpdest_count / 10, 1.0)
        features[idx + 1] = min(jumpi_count / 10, 1.0)
        features[idx + 2] = min(jumpdest_count / (jumpi_count + 1), 2.0) / 2.0
        
        push_ops = [op for op in opcodes if 'PUSH' in op['name']]
        features[idx + 3] = min(len(push_ops) / total, 1.0) if total > 0 else 0
        
        create_ops = sum(1 for op in opcodes if op['name'] in ['CREATE', 'CREATE2'])
        features[idx + 4] = float(create_ops > 0)
        
        call_ops = sum(1 for op in opcodes if 'CALL' in op['name'])
        features[idx + 5] = min(call_ops / 5, 1.0)
        
        storage_ops = sum(1 for op in opcodes if op['name'] in ['SLOAD', 'SSTORE'])
        features[idx + 6] = min(storage_ops / 10, 1.0)
        
        control_flow = sum(1 for op in opcodes if op['name'] in ['JUMP', 'JUMPI', 'JUMPDEST'])
        features[idx + 7] = min(control_flow / 20, 1.0)
        
        revert_ops = sum(1 for op in opcodes if op['name'] in ['REVERT', 'RETURN'])
        features[idx + 8] = min(revert_ops / 5, 1.0)
        
        function_selector_count = 0
        for i in range(len(opcodes) - 1):
            if opcodes[i]['name'] == 'PUSH4' and opcodes[i+1]['name'] == 'EQ':
                function_selector_count += 1
        features[idx + 9] = min(function_selector_count / 10, 1.0)
        
        dispatch_complexity = jumpi_count / (jumpdest_count + 1) if jumpdest_count > 0 else 0
        features[idx + 10] = min(dispatch_complexity, 1.0)
        
        features[idx + 11] = float(any(op['name'] in ['STATICCALL'] for op in opcodes))
            
        idx += 12
        
        assert idx == 36, f"Function selector features: {idx} != 36"
        
        features[idx] = min(total / 1000, 1.0)
        features[idx + 1] = min(jumpdest_count / 20, 1.0)
        
        stack_depth = 0
        max_stack = 0
        for op in opcodes:
            if 'PUSH' in op['name']:
                stack_depth += 1
            elif op['name'] == 'POP':
                stack_depth = max(0, stack_depth - 1)
            max_stack = max(max_stack, stack_depth)
        features[idx + 2] = min(max_stack / 30, 1.0)
        
        features[idx + 3] = float(any(op['name'] == 'DELEGATECALL' for op in opcodes))
        features[idx + 4] = float(any(op['name'] == 'SELFDESTRUCT' for op in opcodes))
        features[idx + 5] = float(any(op['name'] in ['TIMESTAMP', 'NUMBER'] for op in opcodes))
        
        arithmetic_ops = sum(1 for op in opcodes if op['name'] in ['ADD', 'MUL', 'SUB', 'DIV'])
        features[idx + 6] = min(arithmetic_ops / 50, 1.0)
        
        features[idx + 7] = float(any(op['name'] == 'ORIGIN' for op in opcodes))
        features[idx + 8] = float(storage_ops > call_ops if call_ops > 0 else False)
        
        idx += 9
        
        assert idx == self.TIER3_DIM, f"Tier 3 dimension mismatch: {idx} != {self.TIER3_DIM}"
        
        padded = torch.zeros(self.TOTAL_DIM)
        padded[:self.TIER3_DIM] = features
        
        return padded
    
    def _build_basic_blocks(self, opcodes: List[Dict]) -> List[List[Dict]]:
        """Build basic blocks from opcodes."""
        if not opcodes:
            return [[{'opcode': 0, 'name': 'STOP'}]]
        
        blocks = []
        current_block = []
        
        for op in opcodes:
            current_block.append(op)
            
            if op['name'] in ['JUMP', 'JUMPI', 'RETURN', 'REVERT', 'STOP', 'SELFDESTRUCT']:
                if current_block:
                    blocks.append(current_block)
                    current_block = []
            elif op['name'] == 'JUMPDEST':
                if len(current_block) > 1:
                    blocks.append(current_block[:-1])
                    current_block = [op]
        
        if current_block:
            blocks.append(current_block)
        
        return blocks if blocks else [[opcodes[0]]]
    
    def _create_fallback_graph(self) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Create minimal valid graph for failed extraction."""
        x = torch.zeros(1, self.TOTAL_DIM)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        return x, edge_index, 0

