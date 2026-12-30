# MITRE ATT&CK Attack Category Mapping Table

> [!IMPORTANT]
> **Status**: *To be confirmed with the guide*

This mapping defines the ground-truth target MITRE ATT&CK techniques used for evaluating retrieval precision on non-abstained anomalous network flows.

| NetFlow Attack Category | Ground-Truth Target MITRE Technique ID | MITRE Technique Name | Target Tactic |
| :--- | :--- | :--- | :--- |
| **DoS / DDoS** | `T1498` / `T1499` | Network Denial of Service / Endpoint Denial of Service | Impact |
| **Reconnaissance** | `T1595` / `T1046` | Active Scanning / Network Service Discovery | Reconnaissance / Discovery |
| **Exploits** | `T1190` | Exploit Public-Facing Application | Initial Access |
| **Backdoor / C2** | `T1095` / `T1572` | Non-Application Layer Protocol / Protocol Tunneling | Command and Control |
| **Fuzzers** | `T1595.002` / `T1499` | Vulnerability Scanning / Endpoint DoS | Reconnaissance / Impact |
| **Generic** | `T1190` / `T1059` | Exploit Public-Facing Application / Execution | Initial Access / Execution |
| **Shellcode** | `T1059.004` / `T1203` | Unix Shell / Exploitation for Client Execution | Execution |
| **Worms** | `T1080` / `T1570` | Taint Shared Content / Lateral Tool Transfer | Lateral Movement |
| **Analysis** | `T1595.002` | Vulnerability Scanning | Reconnaissance |
