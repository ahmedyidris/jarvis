# Computer Networking Learning & Career Roadmap

Structured technical reference covering core networking fundamentals, hands-on tools, tiered certifications, target roles, and an ordered lab-to-production progression.

## 1. Core Networking Fundamentals

- **Network Types & Topologies**: LAN, WAN, WLAN, SOHO vs. campus/enterprise designs, physical vs. logical topologies.
- **Layered Models**: OSI 7-layer reference model and the 4/5-layer TCP/IP suite, PDUs (bits, frames, packets, segments), and encapsulation/decapsulation.
- **IP Addressing & Subnetting**: IPv4 structure, CIDR notation, VLSM, private RFC 1918 / CGNAT / loopback ranges, ARP, ICMP, and IPv6 addressing fundamentals.
- **Switching & Routing Hardware**: L2 Ethernet switches (CAM/MAC tables, collision vs. broadcast domains) and L3 routers (routing tables, longest-prefix match, default gateways).
- **VLANs & Trunking**: IEEE 802.1Q VLAN tagging, access vs. trunk ports, STP loop prevention basics, and inter-VLAN routing (router-on-a-stick / L3 SVI).
- **Core Infrastructure Services**: DHCP (DORA lease lifecycle), DNS (recursive/authoritative resolution and records), NAT/PAT (overload, port forwarding).
- **Routing & Switching Protocols**: Static/default routes, dynamic routing concepts (OSPF areas/cost, BGP path selection overview), and link aggregation.
- **Network Security Basics**: Stateful/stateless firewalls, ACLs, port security, network segmentation, SSH management hardening, and VPN/tunneling concepts.
- **Wireless Networking**: 802.11 standards, 2.4 / 5 / 6 GHz channels & interference, SSIDs, AP deployment, roaming, and WPA2/WPA3 authentication.

## 2. Essential Networking Tools

| Tool | Primary Use Case |
| --- | --- |
| **Cisco Packet Tracer** | Beginner/CCNA topology simulation (VLANs, trunks, OSPF, ACLs, DHCP/NAT) without hardware |
| **GNS3** | Multi-vendor network emulation running real router/switch/appliance images |
| **Wireshark** | Packet capture (`pcap`) inspection, TCP three-way handshakes, DNS/DHCP debugging, TLS metadata |
| **PuTTY** | Serial console, Telnet (lab only), and SSH CLI administration across switches/routers |
| **MikroTik WinBox** | GUI & terminal administration for RouterOS firewalls, queues, CAPsMAN Wi-Fi, and routing |
| **Linux Networking Utilities** | Host diagnostics using `ip`, `ss`, `ping`, `traceroute`, `dig`, `tcpdump`, `curl`, and `nmcli` |

## 3. Tiered Certification Path

- **Beginner**:
  - **CompTIA Network+** — vendor-neutral fundamentals, cabling, protocols, and troubleshooting
  - **Cisco CCST Networking** — entry-level Cisco networking verification and lab essentials
- **Intermediate**:
  - **Cisco CCNA** — enterprise switching, VLANs, OSPF, NAT/ACLs, IP services, and automation basics
  - **MikroTik MTCNA** — RouterOS routing, bridging, wireless, firewalling, and ISP/SME operations
- **Advanced**:
  - **Cisco CCNP Enterprise** — advanced routing (`BGP`/`OSPF`), campus architecture, and SD-Access/SD-WAN
  - **MikroTik MTCRE** — complex RouterOS static/dynamic routing, tunnels, and OSPF engineering
  - **CompTIA Security+** — network defense, identity/PKI, threat response, and zero-trust hardening

## 4. Target Career Roles

- **IT / Network Support Technician** — endpoint connectivity, cable/Wi-Fi triage, switch port & DHCP/DNS support
- **Network Administrator / Network Engineer** — campus/branch LAN/WAN operations, firewall policy, and lifecycle upgrades
- **NOC Technician** — 24/7 telemetry monitoring, incident escalation, BGP/circuit outage verification
- **Wireless / Network Security Specialist** — RF survey, segmented guest/corp WLANs, NAC, firewall/VPN hardening
- **Infrastructure Engineer** — hybrid cloud/on-prem routing, virtualization networking, automation, and reliability

## 5. Practical Hands-On Progression

1. **OS & CLI Basics**: Inspect local interfaces, routes, sockets, and DNS on Linux (`ip`, `ss`, `dig`, `tcpdump`) and Windows (`ipconfig`, `tracert`, `nslookup`).
2. **Subnetting Fluency**: Practice rapid IPv4 CIDR/VLSM boundary calculations on paper until subnet boundaries are automatic.
3. **Packet Tracer Core Labs**: Build multi-switch/router topologies covering VLANs, 802.1Q trunks, DHCP relays, NAT, and OSPF.
4. **CCNA-Level Troubleshooting**: Break and fix ACL ordering, native VLAN mismatches, and asymmetric routes using `show` commands and Wireshark captures.
5. **MikroTik & Linux Practice**: Configure RouterOS in WinBox (or GNS3) alongside Linux firewall/routing VMs.
6. **Small Enterprise Capstone**: Design and document a complete multi-VLAN network integrating Wi-Fi APs, access/distribution switches, dual-ISP router failover, DHCP/DNS/NAT, and Wireshark verification.
7. **Portfolio, Resume & Applications**: Publish sanitized topology diagrams and lab runbooks, tailor resumes to measurable troubleshooting outcomes, and apply to internships, NOC, and network support roles.
