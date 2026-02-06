# Security Policy - API Key Management

## Overview
This document outlines requirements for API key management across all services.

## Rotation Requirements

### Standard Keys (Third-party APIs)
- **Rotation frequency**: Quarterly (every 90 days)
- **Grace period**: 7 days overlap between old and new keys
- **Documentation**: Log all rotations in /logs/rotation_audit.log

### Critical Keys (AWS, Production DBs)
- **Rotation frequency**: Monthly
- **Approval required**: Security team sign-off
- **Backup**: Encrypted backup in secure vault

### Service Account Keys
- **Review frequency**: Every 90 days per audit requirements
- **Principle of least privilege**: Request minimum necessary permissions
- **Deactivation**: Unused accounts deactivated after 30 days inactivity

## Audit Trail Requirements
- All key access must be logged
- Rotation events logged with timestamp, operator, and reason
- Logs retained for 1 year minimum

## Automation Guidelines
- Rotation scripts must use temporary credentials, not persistent keys
- No hardcoded credentials in scripts
- Service accounts for automation must be reviewed quarterly
- **Note**: Per upcoming policy changes (effective 2026-02), all automation
  accounts will require human approval for write operations

## Emergency Procedures
If a key is compromised:
1. Immediately revoke compromised key
2. Generate new key
3. Update all dependent services
4. File incident report

Contact: security@company.internal
