"""
Stockout Alert System for 7-Eleven Sales Forecasting
=====================================================
Sends email alerts to different teams based on alert criticality.

Industry Standard:
- CRITICAL → Store Manager + Inventory Team + Supply Chain + Regional Manager
- WARNING  → Store Manager + Inventory Team
- INFO     → Store Manager only
"""

import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import List, Dict
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# CONFIGURATION
# ============================================================================

# Thresholds (adjust based on your business needs)
ALERT_CONFIG = {
    "CRITICAL_THRESHOLD": 200,    # Units - URGENT stockout risk
    "HIGH_THRESHOLD": 150,        # Units - High demand alert
    "LOW_THRESHOLD": 20,          # Units - Overstock risk
}

# Email Configuration (from .env file)
EMAIL_CONFIG = {
    "SMTP_SERVER": os.getenv("SMTP_SERVER", "smtp.gmail.com"),
    "SMTP_PORT": int(os.getenv("SMTP_PORT", "587")),
    "SENDER_EMAIL": os.getenv("SENDER_EMAIL", ""),
    "SENDER_PASSWORD": os.getenv("SENDER_PASSWORD", ""),
}

# Recipients based on role (from .env file)
RECIPIENTS = {
    "STORE_MANAGER": os.getenv("STORE_MANAGER_EMAIL", ""),
    "INVENTORY_TEAM": os.getenv("INVENTORY_TEAM_EMAIL", ""),
    "SUPPLY_CHAIN": os.getenv("SUPPLY_CHAIN_EMAIL", ""),
    "REGIONAL_MANAGER": os.getenv("REGIONAL_MANAGER_EMAIL", ""),
}

# Who receives which alert level
ALERT_RECIPIENTS = {
    "CRITICAL": ["STORE_MANAGER", "INVENTORY_TEAM", "SUPPLY_CHAIN", "REGIONAL_MANAGER"],
    "WARNING": ["STORE_MANAGER", "INVENTORY_TEAM"],
    "INFO": ["STORE_MANAGER"],
}

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AlertSystem")

# ============================================================================
# ALERT SERVICE CLASS
# ============================================================================

class StockoutAlertService:
    """Handles stockout and overstock alerts with role-based notifications"""
    
    def __init__(self):
        self.alerts_sent = []
        self.email_enabled = self._check_email_config()
    
    def _check_email_config(self) -> bool:
        """Check if email is configured"""
        if EMAIL_CONFIG["SENDER_EMAIL"] and EMAIL_CONFIG["SENDER_PASSWORD"]:
            return True
        logger.warning("Email not configured. Alerts will only be logged.")
        return False
    
    def _get_recipients_for_level(self, level: str) -> List[str]:
        """Get email addresses based on alert level"""
        roles = ALERT_RECIPIENTS.get(level, ["STORE_MANAGER"])
        emails = []
        for role in roles:
            email = RECIPIENTS.get(role, "")
            if email:
                emails.append(email)
        return emails
    
    def check_prediction(self, prediction: Dict) -> Dict:
        """
        Check a single prediction and return alert if needed.
        
        Args:
            prediction: Dict with keys: store_id, sku, predicted_units, date
            
        Returns:
            Alert dict or None
        """
        predicted_units = prediction.get("predicted_units", 0)
        store_id = prediction.get("store_id", "Unknown")
        sku = prediction.get("sku", "Unknown")
        date = prediction.get("date", "Unknown")
        
        alert = None
        
        # Check thresholds
        if predicted_units >= ALERT_CONFIG["CRITICAL_THRESHOLD"]:
            alert = {
                "level": "CRITICAL",
                "type": "STOCKOUT_RISK",
                "message": f"🚨 CRITICAL: Very high demand predicted!",
                "store_id": store_id,
                "sku": sku,
                "date": date,
                "predicted_units": predicted_units,
                "action": "URGENT: Order additional stock immediately",
                "recipients": self._get_recipients_for_level("CRITICAL")
            }
        elif predicted_units >= ALERT_CONFIG["HIGH_THRESHOLD"]:
            alert = {
                "level": "WARNING",
                "type": "HIGH_DEMAND",
                "message": f"⚠️ HIGH DEMAND: Stock may run low",
                "store_id": store_id,
                "sku": sku,
                "date": date,
                "predicted_units": predicted_units,
                "action": "Consider ordering extra stock",
                "recipients": self._get_recipients_for_level("WARNING")
            }
        elif predicted_units <= ALERT_CONFIG["LOW_THRESHOLD"]:
            alert = {
                "level": "INFO",
                "type": "OVERSTOCK_RISK",
                "message": f"📉 LOW DEMAND: Potential overstock",
                "store_id": store_id,
                "sku": sku,
                "date": date,
                "predicted_units": predicted_units,
                "action": "Consider reducing stock order",
                "recipients": self._get_recipients_for_level("INFO")
            }
        
        if alert:
            self._log_alert(alert)
            if self.email_enabled:
                self._send_individual_alert(alert)
            
        return alert
    
    def check_batch_predictions(self, predictions: List[Dict]) -> List[Dict]:
        """
        Check multiple predictions and return all alerts.
        
        Args:
            predictions: List of prediction dicts
            
        Returns:
            List of alerts
        """
        alerts = []
        for pred in predictions:
            alert = self.check_prediction(pred)
            if alert:
                alerts.append(alert)
        
        # Send summary to Supply Chain and Regional Manager
        if alerts and self.email_enabled:
            self._send_summary_to_leadership(alerts)
        
        return alerts
    
    def _log_alert(self, alert: Dict):
        """Log alert to console and file"""
        level = alert["level"]
        recipients = ", ".join(alert["recipients"]) if alert["recipients"] else "None configured"
        msg = f"[{level}] {alert['message']} | Store: {alert['store_id']} | SKU: {alert['sku']} | Date: {alert['date']} | Units: {alert['predicted_units']} | Notifying: {recipients}"
        
        if level == "CRITICAL":
            logger.critical(msg)
        elif level == "WARNING":
            logger.warning(msg)
        else:
            logger.info(msg)
        
        self.alerts_sent.append(alert)
    
    def _send_individual_alert(self, alert: Dict) -> bool:
        """Send alert email to appropriate recipients"""
        if not alert["recipients"]:
            logger.warning(f"No recipients configured for {alert['level']} alerts")
            return False
        
        try:
            subject = f"[{alert['level']}] {alert['type']} - Store {alert['store_id']}"
            
            body = f"""
7-Eleven Inventory Alert
========================
Level: {alert['level']}
Type: {alert['type']}

Details:
--------
Store: {alert['store_id']}
SKU: {alert['sku']}
Date: {alert['date']}
Predicted Units: {alert['predicted_units']}

Recommended Action:
{alert['action']}

--------
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
This is an automated alert from the Sales Forecasting System.
"""
            
            # Send to all recipients for this alert level
            for recipient in alert["recipients"]:
                self._send_email(subject, body, recipient)
            
            logger.info(f"✅ Alert sent to {len(alert['recipients'])} recipients")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to send alert email: {e}")
            return False
    
    def _send_summary_to_leadership(self, alerts: List[Dict]) -> bool:
        """Send daily summary to Supply Chain and Regional Manager"""
        leadership_emails = []
        if RECIPIENTS["SUPPLY_CHAIN"]:
            leadership_emails.append(RECIPIENTS["SUPPLY_CHAIN"])
        if RECIPIENTS["REGIONAL_MANAGER"]:
            leadership_emails.append(RECIPIENTS["REGIONAL_MANAGER"])
        
        if not leadership_emails:
            return False
        
        try:
            # Count by level
            critical_count = sum(1 for a in alerts if a["level"] == "CRITICAL")
            warning_count = sum(1 for a in alerts if a["level"] == "WARNING")
            info_count = sum(1 for a in alerts if a["level"] == "INFO")
            
            subject = f"📊 Daily Inventory Alert Summary: {critical_count} Critical, {warning_count} Warnings"
            
            body = f"""
7-Eleven Sales Forecasting - Daily Alert Summary
================================================
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

SUMMARY
-------
🚨 Critical Alerts: {critical_count}
⚠️  Warning Alerts: {warning_count}
📉 Info Alerts: {info_count}
📊 Total Alerts: {len(alerts)}

CRITICAL ALERTS (Immediate Action Required)
-------------------------------------------
"""
            # Add critical alerts
            critical_alerts = [a for a in alerts if a["level"] == "CRITICAL"]
            if critical_alerts:
                for alert in critical_alerts:
                    body += f"• Store {alert['store_id']} | SKU {alert['sku']} | {alert['predicted_units']} units | {alert['date']}\n"
            else:
                body += "None\n"
            
            body += """
WARNING ALERTS (Review Required)
--------------------------------
"""
            # Add warning alerts
            warning_alerts = [a for a in alerts if a["level"] == "WARNING"]
            if warning_alerts:
                for alert in warning_alerts:
                    body += f"• Store {alert['store_id']} | SKU {alert['sku']} | {alert['predicted_units']} units | {alert['date']}\n"
            else:
                body += "None\n"

            body += """
--------
This is an automated summary from the Sales Forecasting System.
For detailed information, please check the Power BI dashboard.
"""
            
            # Send to leadership
            for recipient in leadership_emails:
                self._send_email(subject, body, recipient)
            
            logger.info(f"✅ Summary sent to {len(leadership_emails)} leadership recipients")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to send summary email: {e}")
            return False
    
    def _send_email(self, subject: str, body: str, recipient: str):
        """Send email using SMTP"""
        msg = MIMEMultipart()
        msg["From"] = EMAIL_CONFIG["SENDER_EMAIL"]
        msg["To"] = recipient
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))
        
        with smtplib.SMTP(EMAIL_CONFIG["SMTP_SERVER"], EMAIL_CONFIG["SMTP_PORT"]) as server:
            server.starttls()
            server.login(EMAIL_CONFIG["SENDER_EMAIL"], EMAIL_CONFIG["SENDER_PASSWORD"])
            server.send_message(msg)


# ============================================================================
# HELPER FUNCTION (Call this from forpred.py)
# ============================================================================

def check_and_alert(predictions: List[Dict]) -> List[Dict]:
    """
    Main function to check predictions and send alerts.
    
    Usage in forpred.py:
        from alert_system import check_and_alert
        alerts = check_and_alert(prediction_results)
    
    Args:
        predictions: List of dicts with store_id, sku, date, predicted_units
        
    Returns:
        List of alerts generated
    """
    alert_service = StockoutAlertService()
    return alert_service.check_batch_predictions(predictions)


# ============================================================================
# TEST (Run this file directly to test)
# ============================================================================

if __name__ == "__main__":
    # Test predictions
    test_predictions = [
        {"store_id": "SE_001", "sku": "SKU_001", "date": "2025-01-15", "predicted_units": 250},  # Critical
        {"store_id": "SE_001", "sku": "SKU_002", "date": "2025-01-15", "predicted_units": 160},  # Warning
        {"store_id": "SE_002", "sku": "SKU_001", "date": "2025-01-15", "predicted_units": 80},   # Normal
        {"store_id": "SE_002", "sku": "SKU_003", "date": "2025-01-15", "predicted_units": 15},   # Low demand
    ]
    
    print("\n" + "="*60)
    print("TESTING STOCKOUT ALERT SYSTEM")
    print("="*60)
    print("\nAlert Routing:")
    print("  CRITICAL → Store Manager + Inventory + Supply Chain + Regional")
    print("  WARNING  → Store Manager + Inventory")
    print("  INFO     → Store Manager only")
    print("="*60 + "\n")
    
    alerts = check_and_alert(test_predictions)
    
    print(f"\n{'='*60}")
    print(f"Total Alerts Generated: {len(alerts)}")
    print("="*60)