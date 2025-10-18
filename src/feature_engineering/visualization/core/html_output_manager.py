"""
HTML Output Manager
===================

Manages HTML output generation for interactive dashboards.
Creates professional web-based visualizations with tabs and navigation.
"""

import json
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging


class HTMLOutputManager:
    """
    Manages HTML dashboard creation and output
    """
    
    def __init__(self):
        """Initialize HTML output manager"""
        self.logger = logging.getLogger(__name__)
        self.template_dir = Path(__file__).parent.parent / "templates"
        
    def create_dashboard(self,
                        data: pd.DataFrame,
                        figures: Dict[str, go.Figure],
                        output_path: str,
                        title: str = "BTC Feature Engineering Dashboard") -> str:
        """
        Create interactive HTML dashboard with all visualizations
        
        Args:
            data: DataFrame with feature data
            figures: Dictionary of feature_type -> Figure
            output_path: Path for output HTML file
            title: Dashboard title
            
        Returns:
            Path to generated HTML file
        """
        self.logger.info(f"Creating dashboard with {len(figures)} visualizations")
        
        # Convert figures to JSON
        charts_json = {}
        for feature_type, fig in figures.items():
            try:
                charts_json[feature_type] = fig.to_json()
                self.logger.debug(f"Converted {feature_type} figure to JSON")
            except Exception as e:
                self.logger.error(f"Failed to convert {feature_type} figure: {e}")
        
        # Generate statistics
        stats = self._generate_stats(data)
        
        # Create HTML content
        html_content = self._generate_dashboard_html(
            title=title,
            charts_json=charts_json,
            stats=stats,
            timestamp=datetime.now()
        )
        
        # Save to file
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"Dashboard saved to: {output_file}")
        return str(output_file)
    
    def _generate_stats(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Generate summary statistics for the dashboard"""
        stats = {
            'total_rows': len(data),
            'total_features': len(data.columns),
            'date_range': '',
            'feature_groups': {}
        }
        
        # Date range
        if 'time' in data.columns:
            min_date = data['time'].min()
            max_date = data['time'].max()
            stats['date_range'] = f"{min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}"
        
        # Feature group counts
        feature_groups = {
            'RPN Features': len([col for col in data.columns if any(x in col.lower() for x in ['rpn', 'cwt', 'kalman'])]),
            'Binning Features': len([col for col in data.columns if 'bin' in col.lower()]),
            'Dominance Features': len([col for col in data.columns if 'dominance' in col.lower()]),
            'Signal Features': len([col for col in data.columns if 'signal' in col.lower()]),
            'Transfer Features': len([col for col in data.columns if 'transfer' in col.lower()])
        }
        stats['feature_groups'] = {k: v for k, v in feature_groups.items() if v > 0}
        
        return stats
    
    def _generate_dashboard_html(self,
                               title: str,
                               charts_json: Dict[str, str],
                               stats: Dict[str, Any],
                               timestamp: datetime) -> str:
        """Generate complete HTML dashboard"""
        
        # Generate tab buttons HTML
        tab_buttons = self._generate_tab_buttons(charts_json.keys())
        
        # Generate tab content HTML
        tab_content = self._generate_tab_content(charts_json.keys())
        
        # Generate stats cards HTML
        stats_html = self._generate_stats_html(stats)
        
        return f'''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        {self._get_css_styles()}
    </style>
</head>
<body>
    <div class="header">
        <div class="header-content">
            <h1>🔮 {title}</h1>
            <div class="header-info">
                <div class="timestamp">Generated: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}</div>
            </div>
        </div>
    </div>
    
    <div class="stats-section">
        {stats_html}
    </div>
    
    <div class="tabs">
        {tab_buttons}
    </div>
    
    <div class="content">
        <div id="overview" class="tab-content active">
            <div class="overview-grid">
                <div class="overview-card">
                    <h3>📊 Dashboard Overview</h3>
                    <p>This interactive dashboard provides comprehensive analysis of Bitcoin feature engineering data.</p>
                    <ul>
                        <li><strong>Time Range Selector:</strong> Use the range slider below charts to focus on specific periods</li>
                        <li><strong>Interactive Hover:</strong> Hover over charts to see detailed values with crosshair</li>
                        <li><strong>Zoom & Pan:</strong> Click and drag to zoom, double-click to reset</li>
                        <li><strong>Export:</strong> Use the camera icon to save charts as PNG</li>
                    </ul>
                </div>
                <div class="overview-card">
                    <h3>🎯 Navigation Guide</h3>
                    <div class="nav-guide">
                        <div class="nav-item"><span class="nav-icon">📈</span> RPN Analysis - Risk Priority Number features</div>
                        <div class="nav-item"><span class="nav-icon">🎯</span> Market States - Binning and clustering analysis</div>
                        <div class="nav-item"><span class="nav-icon">👑</span> Dominance - Market dominance and regime analysis</div>
                        <div class="nav-item"><span class="nav-icon">⚡</span> Trading Signals - Signal generation and analysis</div>
                        <div class="nav-item"><span class="nav-icon">💸</span> Transfer Volume - On-chain transfer analysis</div>
                    </div>
                </div>
            </div>
        </div>
        
        {tab_content}
    </div>
    
    <div class="footer">
        <p>🔮 BTC Feature Engineering Dashboard | Powered by Plotly & Python | Generated with VisualizationAgent</p>
    </div>
    
    <script>
        // Chart data
        const chartsData = {json.dumps(charts_json)};
        
        // Configuration for all charts
        const plotConfig = {{
            responsive: true,
            displayModeBar: true,
            displaylogo: false,
            modeBarButtonsToAdd: ['drawline', 'drawopenpath', 'eraseshape'],
            modeBarButtonsToRemove: ['lasso2d', 'select2d'],
            toImageButtonOptions: {{
                format: 'png',
                filename: 'btc_feature_analysis',
                height: 1080,
                width: 1920,
                scale: 2
            }},
            scrollZoom: true,
            doubleClick: 'reset'
        }};
        
        // Initialize all charts
        function initializeCharts() {{
            Object.keys(chartsData).forEach(chartType => {{
                try {{
                    const chartData = JSON.parse(chartsData[chartType]);
                    const chartDiv = document.getElementById(`${{chartType}}-chart`);
                    
                    if (chartDiv) {{
                        Plotly.newPlot(chartDiv, chartData.data, chartData.layout, plotConfig);
                        console.log(`Initialized ${{chartType}} chart`);
                    }}
                }} catch (error) {{
                    console.error(`Failed to initialize ${{chartType}} chart:`, error);
                }}
            }});
        }}
        
        // Tab switching functionality
        function showTab(tabName) {{
            // Hide all tab contents
            document.querySelectorAll('.tab-content').forEach(content => {{
                content.classList.remove('active');
            }});
            
            // Remove active class from all tabs
            document.querySelectorAll('.tab').forEach(tab => {{
                tab.classList.remove('active');
            }});
            
            // Show selected tab content
            const selectedContent = document.getElementById(tabName);
            if (selectedContent) {{
                selectedContent.classList.add('active');
            }}
            
            // Add active class to clicked tab
            const clickedTab = event.target;
            clickedTab.classList.add('active');
            
            // Trigger Plotly resize for responsive charts
            setTimeout(() => {{
                window.dispatchEvent(new Event('resize'));
            }}, 100);
        }}
        
        // Auto-resize charts on window resize
        window.addEventListener('resize', () => {{
            Object.keys(chartsData).forEach(chartType => {{
                const chartDiv = document.getElementById(`${{chartType}}-chart`);
                if (chartDiv && chartDiv.data) {{
                    Plotly.Plots.resize(chartDiv);
                }}
            }});
        }});
        
        // Initialize dashboard
        document.addEventListener('DOMContentLoaded', () => {{
            initializeCharts();
            console.log('Dashboard initialized successfully');
        }});
        
        // Export data functionality
        function exportVisibleData(chartType) {{
            const chartDiv = document.getElementById(`${{chartType}}-chart`);
            if (chartDiv && chartDiv.data) {{
                // This would implement data export functionality
                console.log(`Exporting data for ${{chartType}}`);
                alert('Data export functionality would be implemented here');
            }}
        }}
    </script>
</body>
</html>
        '''
    
    def _generate_tab_buttons(self, chart_types: List[str]) -> str:
        """Generate HTML for tab navigation buttons"""
        buttons = ['<button class="tab active" onclick="showTab(\'overview\')">🏠 Overview</button>']
        
        tab_config = {
            'rpn': {'label': '📈 RPN Analysis', 'name': 'rpn'},
            'binning': {'label': '🎯 Market States', 'name': 'binning'},
            'dominance': {'label': '👑 Dominance', 'name': 'dominance'},
            'signal': {'label': '⚡ Signals', 'name': 'signal'},
            'transfer': {'label': '💸 Transfer Volume', 'name': 'transfer'}
        }
        
        for chart_type in chart_types:
            if chart_type in tab_config:
                config = tab_config[chart_type]
                buttons.append(f'<button class="tab" onclick="showTab(\'{config["name"]}\')">{config["label"]}</button>')
        
        return '\n        '.join(buttons)
    
    def _generate_tab_content(self, chart_types: List[str]) -> str:
        """Generate HTML for tab content areas"""
        content_sections = []
        
        for chart_type in chart_types:
            title = chart_type.replace('_', ' ').title()
            content_sections.append(f'''
        <div id="{chart_type}" class="tab-content">
            <div class="chart-header">
                <h2>{title} Analysis</h2>
                <div class="chart-controls">
                    <button class="export-btn" onclick="exportVisibleData('{chart_type}')">
                        📊 Export Data
                    </button>
                </div>
            </div>
            <div class="chart-container">
                <div id="{chart_type}-chart" class="chart"></div>
            </div>
        </div>''')
        
        return '\n        '.join(content_sections)
    
    def _generate_stats_html(self, stats: Dict[str, Any]) -> str:
        """Generate HTML for statistics cards"""
        stats_cards = [
            f'<div class="stat-card"><div class="stat-label">Total Records</div><div class="stat-value">{stats["total_rows"]:,}</div></div>',
            f'<div class="stat-card"><div class="stat-label">Features</div><div class="stat-value">{stats["total_features"]}</div></div>',
        ]
        
        if stats['date_range']:
            stats_cards.append(f'<div class="stat-card"><div class="stat-label">Date Range</div><div class="stat-value">{stats["date_range"]}</div></div>')
        
        # Add feature group counts
        for group_name, count in stats.get('feature_groups', {}).items():
            if count > 0:
                stats_cards.append(f'<div class="stat-card"><div class="stat-label">{group_name}</div><div class="stat-value">{count}</div></div>')
        
        newline_indent = '\n        '
        return f'<div class="stats-grid">{newline_indent.join(stats_cards)}</div>'
    
    def _get_css_styles(self) -> str:
        """Get CSS styles for the dashboard"""
        return '''
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #0A0E27 0%, #141B35 100%);
            color: #E4E7EB;
            min-height: 100vh;
        }
        
        .header {
            background: linear-gradient(135deg, #141B35 0%, #1A1F3A 100%);
            border-bottom: 2px solid #2D3561;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }
        
        .header-content {
            max-width: 1400px;
            margin: 0 auto;
            padding: 25px 40px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .header h1 {
            font-size: 32px;
            font-weight: 700;
            background: linear-gradient(135deg, #00D4FF 0%, #7B61FF 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            text-shadow: 0 0 20px rgba(0, 212, 255, 0.3);
        }
        
        .timestamp {
            color: #9CA3AF;
            font-size: 14px;
            font-weight: 500;
        }
        
        .stats-section {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px 40px;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }
        
        .stat-card {
            background: rgba(26, 31, 58, 0.6);
            border: 1px solid #2D3561;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            transition: all 0.3s ease;
            backdrop-filter: blur(10px);
        }
        
        .stat-card:hover {
            border-color: #00D4FF;
            box-shadow: 0 8px 25px rgba(0, 212, 255, 0.15);
            transform: translateY(-2px);
        }
        
        .stat-label {
            color: #9CA3AF;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 8px;
            font-weight: 500;
        }
        
        .stat-value {
            color: #00D4FF;
            font-size: 24px;
            font-weight: 700;
            text-shadow: 0 0 10px rgba(0, 212, 255, 0.3);
        }
        
        .tabs {
            background: linear-gradient(135deg, #141B35 0%, #1A1F3A 100%);
            border-bottom: 1px solid #2D3561;
            padding: 0 40px;
            display: flex;
            gap: 5px;
            overflow-x: auto;
            max-width: 1400px;
            margin: 0 auto;
        }
        
        .tab {
            padding: 15px 24px;
            background: transparent;
            border: none;
            color: #9CA3AF;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            transition: all 0.3s ease;
            border-bottom: 3px solid transparent;
            white-space: nowrap;
            border-radius: 8px 8px 0 0;
            position: relative;
            overflow: hidden;
        }
        
        .tab::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(123, 97, 255, 0.05) 100%);
            opacity: 0;
            transition: opacity 0.3s ease;
        }
        
        .tab:hover::before {
            opacity: 1;
        }
        
        .tab:hover {
            color: #E4E7EB;
            border-bottom-color: rgba(0, 212, 255, 0.5);
        }
        
        .tab.active {
            color: #00D4FF;
            border-bottom-color: #00D4FF;
            box-shadow: 0 0 20px rgba(0, 212, 255, 0.2);
        }
        
        .tab.active::before {
            opacity: 1;
        }
        
        .content {
            max-width: 1400px;
            margin: 0 auto;
            padding: 30px 40px;
        }
        
        .tab-content {
            display: none;
            animation: fadeIn 0.3s ease;
        }
        
        .tab-content.active {
            display: block;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .chart-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
        }
        
        .chart-header h2 {
            font-size: 24px;
            color: #E4E7EB;
            font-weight: 600;
        }
        
        .chart-controls {
            display: flex;
            gap: 10px;
        }
        
        .export-btn {
            background: linear-gradient(135deg, #00D4FF 0%, #7B61FF 100%);
            border: none;
            color: white;
            padding: 10px 20px;
            border-radius: 6px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(0, 212, 255, 0.2);
        }
        
        .export-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0, 212, 255, 0.3);
        }
        
        .chart-container {
            background: rgba(26, 31, 58, 0.4);
            border: 1px solid #2D3561;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        }
        
        .chart {
            min-height: 600px;
            width: 100%;
        }
        
        .overview-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 30px;
        }
        
        .overview-card {
            background: rgba(26, 31, 58, 0.6);
            border: 1px solid #2D3561;
            border-radius: 12px;
            padding: 30px;
            backdrop-filter: blur(10px);
        }
        
        .overview-card h3 {
            color: #00D4FF;
            font-size: 20px;
            margin-bottom: 20px;
            font-weight: 600;
        }
        
        .overview-card p {
            color: #9CA3AF;
            line-height: 1.6;
            margin-bottom: 20px;
        }
        
        .overview-card ul {
            list-style: none;
            padding-left: 0;
        }
        
        .overview-card li {
            color: #E4E7EB;
            line-height: 1.8;
            margin-bottom: 10px;
            padding-left: 20px;
            position: relative;
        }
        
        .overview-card li::before {
            content: '▸';
            color: #00D4FF;
            position: absolute;
            left: 0;
        }
        
        .nav-guide {
            display: flex;
            flex-direction: column;
            gap: 15px;
        }
        
        .nav-item {
            display: flex;
            align-items: center;
            gap: 15px;
            padding: 12px;
            background: rgba(0, 212, 255, 0.05);
            border-radius: 8px;
            border-left: 3px solid #00D4FF;
            transition: all 0.3s ease;
        }
        
        .nav-item:hover {
            background: rgba(0, 212, 255, 0.1);
            transform: translateX(5px);
        }
        
        .nav-icon {
            font-size: 18px;
            width: 24px;
            text-align: center;
        }
        
        .footer {
            background: #141B35;
            border-top: 1px solid #2D3561;
            padding: 20px;
            text-align: center;
            color: #9CA3AF;
            font-size: 14px;
            margin-top: 50px;
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .header-content {
                flex-direction: column;
                gap: 15px;
                text-align: center;
            }
            
            .overview-grid {
                grid-template-columns: 1fr;
            }
            
            .stats-grid {
                grid-template-columns: repeat(2, 1fr);
            }
            
            .tabs {
                padding: 0 20px;
            }
            
            .content {
                padding: 20px;
            }
            
            .chart-header {
                flex-direction: column;
                gap: 15px;
                align-items: flex-start;
            }
        }
        
        /* Scrollbar styling */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: #141B35;
        }
        
        ::-webkit-scrollbar-thumb {
            background: #2D3561;
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: #00D4FF;
        }
        '''