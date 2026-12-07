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
| **Wireshark** | Packet capture (`pcap`) inspection, hands-on packet-capture practice, TCP handshakes, DNS/DHCP debugging, TLS metadata |
| **PuTTY** | Serial console, Telnet (lab only), and SSH CLI administration across physical/lab routers and switches |
| **MikroTik WinBox** | GUI & terminal administration for RouterOS firewalls, queues, CAPsMAN Wi-Fi, and routing |
| **Linux Networking Utilities** | Host diagnostics using `ip`, `ss`, `ping`, `traceroute`, `dig`, `tcpdump`, `curl`, and `nmcli` |

Hands-on lab practice spans emulated/virtual routers, switches, MikroTik topologies, and live `pcap` inspection in Wireshark rather than passive reading alone.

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

## 4. Target Career Roles & Employers

Typical target industry employers include **telecoms, ISPs, banks, international/government organizations, and IT firms**:

- **IT Support Technician** — endpoint troubleshooting, OS/driver/connectivity fixes, and user triage
- **Network Support Technician** — switch port diagnostics, cabling/Wi-Fi triage, DHCP/DNS issue resolution
- **Network Administrator** — campus/branch LAN/WLAN operations, VLAN provisioning, firewall policy maintenance
- **NOC Technician** — 24/7 telemetry monitoring, incident escalation, BGP/circuit outage verification
- **Network Engineer** — enterprise routing/switching design, WAN redundancy, lifecycle upgrades
- **Wireless Network Technician** — RF site surveys, AP channel/power tuning, segmented corporate/guest Wi-Fi
- **Network Security Specialist** — firewall/VPN hardening, ACL auditing, NAC, and threat mitigation
- **Infrastructure Engineer** — hybrid cloud/on-prem routing, virtualization networking, automation, and reliability

## 5. Practical Starting Roadmap (8 Steps)

1. **Networking Fundamentals & Models**: Learn LAN/WAN/WLAN concepts, OSI 7-layer vs. TCP/IP encapsulation, ports, switches, routers, DHCP/DNS/NAT, and wireless basics.
2. **IP Addressing & Subnetting Mastery**: Practice IPv4/CIDR/VLSM subnetting math cleanly until network/broadcast/host ranges and wildcard masks are second nature.
3. **Cisco Packet Tracer Core Labs**: Build multi-switch/router labs configuring VLANs, 802.1Q trunking, router-on-a-stick/SVI, DHCP relay, static routes, and NAT.
4. **CCNA Routing, Switching & Capture Labs**: Combine Packet Tracer/GNS3 OSPF/ACL troubleshooting with hands-on packet captures in Wireshark.
5. **MikroTik (WinBox) & Linux Networking**: Practice RouterOS bridging, firewalling, queues, and routing in WinBox alongside Linux CLI tools (`ip`, `ss`, `dig`, `tcpdump`, `PuTTY` SSH/serial).
6. **Small Enterprise Network Project**: Design and build an end-to-end lab integrating Wi-Fi APs, VLAN segmentation, access/distribution switches, dual-uplink routers, DHCP/DNS/NAT, and ACLs.
7. **Portfolio & Resume Packaging**: Document topology diagrams, configs, and Wireshark verification notes on GitHub/portfolio and tailor resumes around hands-on lab outcomes.
8. **Certifications, Internships & Entry-Level Roles**: Pair `CompTIA Network+` / `Cisco CCST` -> `CCNA` / `MTCNA` credentials with applications for IT/Network Support, NOC Technician, and junior Network Administrator internships/roles across telecoms, ISPs, banks, international/government organizations, and IT firms.
