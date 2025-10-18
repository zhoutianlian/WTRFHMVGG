"""
System monitoring and alerting for the BTC quantitative trading system.
Checks system health, data freshness, and sends alerts when issues are detected.
"""

import configparser
import logging
import smtplib
import os
import requests
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from email.mime.text import MimeText
from email.mime.multipart import MimeMultipart
from sqlalchemy import text

from ..database.schema import get_engine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SystemMonitor:
    """Monitors system health and sends alerts when issues are detected"""
    
    def __init__(self):
        self.config = self._load_config()
        self.engine = get_engine()
        self.alerts_sent = {}  # Track sent alerts to avoid spam
        
    def _load_config(self):
        """Load configuration from config.ini"""
        config = configparser.ConfigParser()
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
        config.read(config_path)
        return config
    
    def check_data_freshness(self) -> Dict[str, any]:
        """
        Check if data in key tables is fresh enough
        
        Returns:
            Dictionary with freshness check results
        """
        checks = {}
        current_time = datetime.now()
        
        try:
            with self.engine.connect() as conn:
                # Check raw data freshness
                result = conn.execute(text("""
                    SELECT MAX(timestamp) as latest_timestamp, COUNT(*) as total_records
                    FROM raw_data
                """))
                row = result.fetchone()
                
                if row and row[0]:
                    time_diff = current_time - row[0]
                    checks['raw_data'] = {
                        'latest_timestamp': row[0],
                        'age_hours': time_diff.total_seconds() / 3600,
                        'total_records': row[1],
                        'status': 'healthy' if time_diff.total_seconds() < 7200 else 'stale',  # 2 hours threshold
                        'message': f"Latest data is {time_diff.total_seconds()/3600:.1f} hours old"
                    }
                else:
                    checks['raw_data'] = {
                        'status': 'critical',
                        'message': 'No raw data found'
                    }
                
                # Check features freshness
                result = conn.execute(text("""
                    SELECT MAX(timestamp) as latest_timestamp, COUNT(*) as total_records
                    FROM features
                """))
                row = result.fetchone()
                
                if row and row[0]:
                    time_diff = current_time - row[0]
                    checks['features'] = {
                        'latest_timestamp': row[0],
                        'age_hours': time_diff.total_seconds() / 3600,
                        'total_records': row[1],
                        'status': 'healthy' if time_diff.total_seconds() < 7200 else 'stale',
                        'message': f"Latest features are {time_diff.total_seconds()/3600:.1f} hours old"
                    }
                else:
                    checks['features'] = {
                        'status': 'critical', 
                        'message': 'No features found'
                    }
                
                # Check model predictions freshness
                result = conn.execute(text("""
                    SELECT MAX(timestamp) as latest_timestamp, COUNT(*) as total_records
                    FROM model_predictions
                """))
                row = result.fetchone()
                
                if row and row[0]:
                    time_diff = current_time - row[0]
                    checks['predictions'] = {
                        'latest_timestamp': row[0],
                        'age_hours': time_diff.total_seconds() / 3600,
                        'total_records': row[1],
                        'status': 'healthy' if time_diff.total_seconds() < 7200 else 'stale',
                        'message': f"Latest prediction is {time_diff.total_seconds()/3600:.1f} hours old"
                    }
                else:
                    checks['predictions'] = {
                        'status': 'warning',
                        'message': 'No predictions found'
                    }
                
        except Exception as e:
            logger.error(f"Failed to check data freshness: {e}")
            checks['database'] = {
                'status': 'critical',
                'message': f'Database connection failed: {str(e)}'
            }
        
        return checks
    
    def check_pipeline_completion(self) -> Dict[str, any]:
        """
        Check if the pipeline has completed successfully recently (heartbeat check)
        
        Returns:
            Dictionary with pipeline status
        """
        try:
            success_file = Path('/tmp/btc_pipeline_last_success')
            
            if success_file.exists():
                # Read last success timestamp
                with open(success_file, 'r') as f:
                    last_success_str = f.read().strip()
                
                try:
                    last_success = datetime.strptime(last_success_str, '%Y-%m-%d %H:%M:%S')
                    time_diff = datetime.now() - last_success
                    
                    return {
                        'last_success': last_success,
                        'age_hours': time_diff.total_seconds() / 3600,
                        'status': 'healthy' if time_diff.total_seconds() < 3600 else 'warning',  # 1 hour threshold
                        'message': f"Last successful pipeline run was {time_diff.total_seconds()/3600:.1f} hours ago"
                    }
                    
                except ValueError:
                    return {
                        'status': 'warning',
                        'message': 'Invalid timestamp format in success file'
                    }
            else:
                return {
                    'status': 'warning',
                    'message': 'No pipeline success file found'
                }
                
        except Exception as e:
            logger.error(f"Failed to check pipeline completion: {e}")
            return {
                'status': 'critical',
                'message': f'Pipeline check failed: {str(e)}'
            }
    
    def check_error_logs(self) -> Dict[str, any]:
        """
        Check for errors in recent log files
        
        Returns:
            Dictionary with error log status
        """
        try:
            log_dir = Path(__file__).parent.parent.parent / 'logs'
            
            if not log_dir.exists():
                return {
                    'status': 'warning',
                    'message': 'Log directory not found'
                }
            
            # Check pipeline log for recent errors
            pipeline_log = log_dir / 'pipeline.log'
            
            if pipeline_log.exists():
                # Look for errors in last 1000 lines
                try:
                    with open(pipeline_log, 'r') as f:
                        lines = f.readlines()
                    
                    recent_lines = lines[-1000:] if len(lines) > 1000 else lines
                    error_count = sum(1 for line in recent_lines if '[ERROR]' in line)
                    
                    if error_count > 0:
                        # Get last few errors
                        error_lines = [line.strip() for line in recent_lines if '[ERROR]' in line]
                        latest_errors = error_lines[-3:] if len(error_lines) > 3 else error_lines
                        
                        return {
                            'error_count': error_count,
                            'status': 'critical' if error_count > 5 else 'warning',
                            'message': f'Found {error_count} errors in recent logs',
                            'latest_errors': latest_errors
                        }
                    else:
                        return {
                            'error_count': 0,
                            'status': 'healthy',
                            'message': 'No recent errors found in logs'
                        }
                        
                except Exception as e:
                    return {
                        'status': 'warning',
                        'message': f'Could not read pipeline log: {str(e)}'
                    }
            else:
                return {
                    'status': 'warning',
                    'message': 'Pipeline log file not found'
                }
                
        except Exception as e:
            logger.error(f"Failed to check error logs: {e}")
            return {
                'status': 'critical',
                'message': f'Log check failed: {str(e)}'
            }
    
    def check_disk_space(self) -> Dict[str, any]:
        """
        Check available disk space
        
        Returns:
            Dictionary with disk space status
        """
        try:
            project_root = Path(__file__).parent.parent.parent
            stat = os.statvfs(str(project_root))
            
            # Calculate space in GB
            total_gb = (stat.f_frsize * stat.f_blocks) / (1024**3)
            free_gb = (stat.f_frsize * stat.f_bavail) / (1024**3)
            used_gb = total_gb - free_gb
            used_percent = (used_gb / total_gb) * 100
            
            status = 'healthy'
            if used_percent > 90:
                status = 'critical'
            elif used_percent > 80:
                status = 'warning'
            
            return {
                'total_gb': round(total_gb, 2),
                'free_gb': round(free_gb, 2),
                'used_gb': round(used_gb, 2),
                'used_percent': round(used_percent, 1),
                'status': status,
                'message': f'Disk usage: {used_percent:.1f}% ({free_gb:.1f}GB free)'
            }
            
        except Exception as e:
            logger.error(f"Failed to check disk space: {e}")
            return {
                'status': 'critical',
                'message': f'Disk space check failed: {str(e)}'
            }
    
    def check_api_health(self) -> Dict[str, any]:
        """
        Check if the API server is responding
        
        Returns:
            Dictionary with API health status
        """
        try:
            response = requests.get('http://localhost:8000/health', timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    'status': 'healthy' if data.get('status') == 'healthy' else 'warning',
                    'message': f"API responded with status: {data.get('status', 'unknown')}",
                    'database_status': data.get('database', 'unknown')
                }
            else:
                return {
                    'status': 'warning',
                    'message': f'API responded with status code: {response.status_code}'
                }
                
        except requests.exceptions.ConnectionError:
            return {
                'status': 'critical',
                'message': 'API server is not responding (connection refused)'
            }
        except requests.exceptions.Timeout:
            return {
                'status': 'warning',
                'message': 'API server response timeout'
            }
        except Exception as e:
            return {
                'status': 'critical',
                'message': f'API health check failed: {str(e)}'
            }
    
    def run_all_checks(self) -> Dict[str, any]:
        """
        Run all system health checks
        
        Returns:
            Dictionary with all check results
        """
        logger.info("Running system health checks...")
        
        checks = {
            'timestamp': datetime.now(),
            'data_freshness': self.check_data_freshness(),
            'pipeline_completion': self.check_pipeline_completion(),
            'error_logs': self.check_error_logs(),
            'disk_space': self.check_disk_space(),
            'api_health': self.check_api_health()
        }
        
        # Determine overall system status
        all_statuses = []
        for check_name, check_result in checks.items():
            if check_name == 'timestamp':
                continue
                
            if isinstance(check_result, dict):
                if 'status' in check_result:
                    all_statuses.append(check_result['status'])
                else:
                    # For nested results (like data_freshness)
                    for sub_check in check_result.values():
                        if isinstance(sub_check, dict) and 'status' in sub_check:
                            all_statuses.append(sub_check['status'])
        
        # Overall status logic
        if 'critical' in all_statuses:
            overall_status = 'critical'
        elif 'warning' in all_statuses:
            overall_status = 'warning' 
        else:
            overall_status = 'healthy'
        
        checks['overall_status'] = overall_status
        
        logger.info(f"System health check completed. Overall status: {overall_status}")
        return checks
    
    def send_email_alert(self, subject: str, message: str, alert_type: str = 'warning'):
        """
        Send email alert
        
        Args:
            subject: Email subject
            message: Email message body
            alert_type: Type of alert (warning, critical)
        """
        try:
            # Check if we've already sent this alert recently (avoid spam)
            alert_key = f"{alert_type}_{subject}"
            now = datetime.now()
            
            if alert_key in self.alerts_sent:
                last_sent = self.alerts_sent[alert_key]
                time_diff = now - last_sent
                
                # Don't send same alert more than once per hour
                if time_diff.total_seconds() < 3600:
                    logger.debug(f"Skipping duplicate alert: {alert_key}")
                    return
            
            # Get email configuration
            email_config = self.config['email']
            admin_email = email_config.get('ADMIN_EMAIL')
            smtp_server = email_config.get('SMTP_SERVER')
            smtp_port = int(email_config.get('SMTP_PORT', 587))
            smtp_user = email_config.get('SMTP_USER')
            smtp_password = email_config.get('SMTP_PASSWORD')
            
            if not all([admin_email, smtp_server, smtp_user, smtp_password]):
                logger.warning("Email configuration incomplete, skipping alert")
                return
            
            # Create message
            msg = MimeMultipart()
            msg['From'] = smtp_user
            msg['To'] = admin_email
            msg['Subject'] = f"[BTC Trading System] {subject}"
            
            # Email body
            body = f"""
BTC Quantitative Trading System Alert

Alert Type: {alert_type.upper()}
Timestamp: {now.strftime('%Y-%m-%d %H:%M:%S')}

{message}

---
This is an automated message from the BTC Trading System monitoring service.
            """
            
            msg.attach(MimeText(body, 'plain'))
            
            # Send email
            with smtplib.SMTP(smtp_server, smtp_port) as server:
                server.starttls()
                server.login(smtp_user, smtp_password)
                server.send_message(msg)
            
            # Record that we sent this alert
            self.alerts_sent[alert_key] = now
            logger.info(f"Email alert sent: {subject}")
            
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
    
    def process_alerts(self, health_results: Dict[str, any]):
        """
        Process health check results and send alerts if needed
        
        Args:
            health_results: Results from run_all_checks()
        """
        overall_status = health_results.get('overall_status', 'unknown')
        
        # Critical system-wide alert
        if overall_status == 'critical':
            critical_issues = []
            
            # Collect all critical issues
            for check_name, check_result in health_results.items():
                if check_name in ['timestamp', 'overall_status']:
                    continue
                
                if isinstance(check_result, dict):
                    if check_result.get('status') == 'critical':
                        critical_issues.append(f"{check_name}: {check_result.get('message', 'No details')}")
                    else:
                        # Check nested results
                        for sub_name, sub_result in check_result.items():
                            if isinstance(sub_result, dict) and sub_result.get('status') == 'critical':
                                critical_issues.append(f"{check_name}.{sub_name}: {sub_result.get('message', 'No details')}")
            
            if critical_issues:
                alert_message = "Critical issues detected:\n\n" + "\n".join(f"• {issue}" for issue in critical_issues)
                self.send_email_alert("CRITICAL: System Issues Detected", alert_message, "critical")
        
        # Warning alerts (less frequent)
        elif overall_status == 'warning':
            warning_issues = []
            
            for check_name, check_result in health_results.items():
                if check_name in ['timestamp', 'overall_status']:
                    continue
                
                if isinstance(check_result, dict):
                    if check_result.get('status') == 'warning':
                        warning_issues.append(f"{check_name}: {check_result.get('message', 'No details')}")
                    else:
                        for sub_name, sub_result in check_result.items():
                            if isinstance(sub_result, dict) and sub_result.get('status') == 'warning':
                                warning_issues.append(f"{check_name}.{sub_name}: {sub_result.get('message', 'No details')}")
            
            if warning_issues:
                alert_message = "Warning issues detected:\n\n" + "\n".join(f"• {issue}" for issue in warning_issues)
                self.send_email_alert("WARNING: System Issues Detected", alert_message, "warning")
    
    def store_health_results(self, health_results: Dict[str, any]):
        """
        Store health check results in database
        
        Args:
            health_results: Results from run_all_checks()
        """
        try:
            with self.engine.connect() as conn:
                timestamp = health_results['timestamp']
                overall_status = health_results.get('overall_status', 'unknown')
                
                # Store overall system health
                conn.execute(text("""
                    INSERT INTO system_health (timestamp, component, status, message, metrics)
                    VALUES (:timestamp, 'system_overall', :status, :message, :metrics)
                """), {
                    'timestamp': timestamp,
                    'status': overall_status,
                    'message': f'Overall system status: {overall_status}',
                    'metrics': json.dumps(health_results)
                })
                
                # Store individual component health
                for component, result in health_results.items():
                    if component in ['timestamp', 'overall_status']:
                        continue
                        
                    if isinstance(result, dict) and 'status' in result:
                        conn.execute(text("""
                            INSERT INTO system_health (timestamp, component, status, message, metrics)
                            VALUES (:timestamp, :component, :status, :message, :metrics)
                        """), {
                            'timestamp': timestamp,
                            'component': component,
                            'status': result['status'],
                            'message': result.get('message', ''),
                            'metrics': json.dumps(result)
                        })
                
                conn.commit()
                logger.info("Health check results stored in database")
                
        except Exception as e:
            logger.error(f"Failed to store health results: {e}")
    
    def run_monitoring_cycle(self):
        """Run a complete monitoring cycle"""
        try:
            logger.info("Starting monitoring cycle...")
            
            # Run all health checks
            health_results = self.run_all_checks()
            
            # Store results in database
            self.store_health_results(health_results)
            
            # Process and send alerts if needed
            self.process_alerts(health_results)
            
            logger.info("Monitoring cycle completed successfully")
            return health_results
            
        except Exception as e:
            logger.error(f"Monitoring cycle failed: {e}")
            
            # Send critical alert about monitoring failure
            self.send_email_alert(
                "CRITICAL: Monitoring System Failure",
                f"The monitoring system itself has failed: {str(e)}",
                "critical"
            )
            
            raise

if __name__ == "__main__":
    monitor = SystemMonitor()
    results = monitor.run_monitoring_cycle()
    
    # Print summary
    print(f"Overall system status: {results.get('overall_status', 'unknown')}")
    print(f"Monitoring completed at: {results.get('timestamp', 'unknown')}")