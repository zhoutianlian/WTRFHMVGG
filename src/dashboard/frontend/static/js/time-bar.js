/**
 * Time Selector Bar Component
 * ==========================
 * 
 * Handles interactive time range selection with smooth animations,
 * real-time updates, and chart synchronization.
 */

class TimeSelector {
    constructor(options = {}) {
        this.options = {
            defaultRange: 'all',
            enableCustomRange: true,
            enableBookmarks: true,
            updateCallback: null,
            ...options
        };

        // State management
        this.state = {
            currentRange: this.options.defaultRange,
            isCustomRange: false,
            fullDataRange: null,
            actualTimeRange: null,
            dataPoints: 0,
            isLoading: false
        };

        // Event handlers
        this.handlers = {
            onRangeChange: this.options.updateCallback || (() => {}),
            onSliderInput: this._throttle(this._handleSliderInput.bind(this), 100),
            onPresetClick: this._handlePresetClick.bind(this),
            onCustomRange: this._handleCustomRange.bind(this),
            onReset: this._handleReset.bind(this)
        };

        // DOM elements (will be set during initialization)
        this.elements = {};

        // Initialize component
        this._initialize();
    }

    /**
     * Initialize the time selector component
     */
    _initialize() {
        this._bindElements();
        this._bindEvents();
        this._loadFullDataRange();
        this._updateDisplay();
        
        console.log('🕒 Time Selector initialized with default range:', this.state.currentRange);
    }

    /**
     * Bind DOM elements
     */
    _bindElements() {
        this.elements = {
            // Main components
            container: document.querySelector('.time-selector-container'),
            slider: document.getElementById('timeRangeSlider'),
            sliderFill: document.getElementById('timeSliderFill'),
            
            // Display elements
            startDate: document.getElementById('startDate'),
            endDate: document.getElementById('endDate'),
            selectedDuration: document.getElementById('selectedDuration'),
            dataPointCount: document.getElementById('dataPointCount'),
            dataResolution: document.getElementById('dataResolution'),
            
            // Preset buttons
            presetButtons: document.querySelectorAll('.time-preset-btn'),
            
            // Action buttons
            customRangeBtn: document.getElementById('customRangeBtn'),
            resetRangeBtn: document.getElementById('resetRangeBtn'),
            bookmarkRangeBtn: document.getElementById('bookmarkRangeBtn'),
            
            // Custom date modal
            customModal: document.getElementById('customDateModal'),
            customStartDate: document.getElementById('customStartDate'),
            customEndDate: document.getElementById('customEndDate'),
            applyCustomRange: document.getElementById('applyCustomRange'),
            cancelCustomRange: document.getElementById('cancelCustomRange'),
            closeCustomModal: document.getElementById('closeCustomModal'),
            
            // Loading indicator
            loadingIndicator: document.getElementById('timeSelectorLoading')
        };
    }

    /**
     * Bind event listeners
     */
    _bindEvents() {
        // Slider events
        if (this.elements.slider) {
            this.elements.slider.addEventListener('input', this.handlers.onSliderInput);
            this.elements.slider.addEventListener('change', () => this._handleSliderChange());
        }

        // Preset button events
        this.elements.presetButtons.forEach(btn => {
            btn.addEventListener('click', (e) => {
                const range = e.currentTarget.dataset.range;
                this.handlers.onPresetClick(range);
            });
        });

        // Action button events
        if (this.elements.customRangeBtn) {
            this.elements.customRangeBtn.addEventListener('click', this.handlers.onCustomRange);
        }
        
        if (this.elements.resetRangeBtn) {
            this.elements.resetRangeBtn.addEventListener('click', this.handlers.onReset);
        }
        
        if (this.elements.bookmarkRangeBtn) {
            this.elements.bookmarkRangeBtn.addEventListener('click', () => this._bookmarkRange());
        }

        // Custom modal events
        if (this.elements.applyCustomRange) {
            this.elements.applyCustomRange.addEventListener('click', () => this._applyCustomRange());
        }
        
        if (this.elements.cancelCustomRange) {
            this.elements.cancelCustomRange.addEventListener('click', () => this._closeCustomModal());
        }
        
        if (this.elements.closeCustomModal) {
            this.elements.closeCustomModal.addEventListener('click', () => this._closeCustomModal());
        }

        // Modal overlay click to close
        if (this.elements.customModal) {
            const overlay = this.elements.customModal.querySelector('.modal-overlay');
            if (overlay) {
                overlay.addEventListener('click', () => this._closeCustomModal());
            }
        }

        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => this._handleKeyboardShortcuts(e));
    }

    /**
     * Load full data range from API or configuration
     */
    async _loadFullDataRange() {
        try {
            // This would typically fetch from your API
            // For now, we'll use a reasonable default range
            const now = new Date();
            const oneYearAgo = new Date(now.getTime() - (365 * 24 * 60 * 60 * 1000));
            
            this.state.fullDataRange = {
                start: oneYearAgo,
                end: now
            };

            console.log('📊 Full data range loaded:', this.state.fullDataRange);
        } catch (error) {
            console.error('❌ Failed to load data range:', error);
            // Fallback to reasonable defaults
            const now = new Date();
            const oneMonthAgo = new Date(now.getTime() - (30 * 24 * 60 * 60 * 1000));
            
            this.state.fullDataRange = {
                start: oneMonthAgo,
                end: now
            };
        }
    }

    /**
     * Handle slider input (real-time updates while dragging)
     */
    _handleSliderInput(event) {
        const sliderValue = parseInt(event.target.value);
        this._updateSliderFill(sliderValue);
        this._updateDisplayFromSlider(sliderValue);
        
        // Mark as custom range if not at 100%
        if (sliderValue < 100) {
            this.state.isCustomRange = true;
            this._updatePresetButtons('custom');
        }
    }

    /**
     * Handle slider change (final value after drag)
     */
    _handleSliderChange() {
        const sliderValue = parseInt(this.elements.slider.value);
        const timeRange = this._sliderValueToTimeRange(sliderValue);
        
        this.state.actualTimeRange = timeRange;
        this.state.currentRange = sliderValue === 100 ? 'all' : 'custom';
        
        this._triggerRangeChange();
    }

    /**
     * Handle preset button clicks
     */
    _handlePresetClick(range) {
        console.log('🎯 Preset selected:', range);
        
        this.state.currentRange = range;
        this.state.isCustomRange = false;
        
        // Calculate time range
        this.state.actualTimeRange = this._calculateTimeRange(range);
        
        // Update UI
        this._updatePresetButtons(range);
        this._updateSliderFromRange(this.state.actualTimeRange);
        this._updateDisplay();
        
        // Trigger change event
        this._triggerRangeChange();
    }

    /**
     * Handle custom range modal
     */
    _handleCustomRange() {
        this._showCustomModal();
    }

    /**
     * Handle reset to all data
     */
    _handleReset() {
        console.log('🔄 Resetting to all data');
        this.state.currentRange = 'all';
        this.state.isCustomRange = false;
        this.state.actualTimeRange = {
            start: null,
            end: this.state.fullDataRange.end
        };
        
        this._updatePresetButtons('all');
        this._updateSliderFromRange(this.state.actualTimeRange);
        this._updateDisplay();
        this._triggerRangeChange();
    }

    /**
     * Show custom date range modal
     */
    _showCustomModal() {
        if (!this.elements.customModal) return;
        
        // Pre-populate with current range
        if (this.state.actualTimeRange.start) {
            this.elements.customStartDate.value = this._dateToInputValue(this.state.actualTimeRange.start);
        }
        this.elements.customEndDate.value = this._dateToInputValue(this.state.actualTimeRange.end);
        
        this.elements.customModal.style.display = 'flex';
        this.elements.customModal.classList.add('animate-fadeIn');
    }

    /**
     * Close custom date range modal
     */
    _closeCustomModal() {
        if (!this.elements.customModal) return;
        
        this.elements.customModal.style.display = 'none';
        this.elements.customModal.classList.remove('animate-fadeIn');
    }

    /**
     * Apply custom date range
     */
    _applyCustomRange() {
        const startDate = new Date(this.elements.customStartDate.value);
        const endDate = new Date(this.elements.customEndDate.value);
        
        // Validate dates
        if (startDate >= endDate) {
            alert('Start date must be before end date');
            return;
        }
        
        if (endDate > this.state.fullDataRange.end) {
            alert('End date cannot be in the future');
            return;
        }
        
        // Apply range
        this.state.currentRange = 'custom';
        this.state.isCustomRange = true;
        this.state.actualTimeRange = { start: startDate, end: endDate };
        
        // Update UI
        this._updatePresetButtons('custom');
        this._updateSliderFromRange(this.state.actualTimeRange);
        this._updateDisplay();
        this._closeCustomModal();
        
        // Trigger change
        this._triggerRangeChange();
    }

    /**
     * Update slider fill visual
     */
    _updateSliderFill(sliderValue) {
        if (this.elements.sliderFill) {
            this.elements.sliderFill.style.width = `${sliderValue}%`;
        }
    }

    /**
     * Update display elements from slider value
     */
    _updateDisplayFromSlider(sliderValue) {
        const timeRange = this._sliderValueToTimeRange(sliderValue);
        this._updateDateDisplay(timeRange);
        this._updateDurationDisplay(timeRange);
    }

    /**
     * Update preset button states
     */
    _updatePresetButtons(activeRange) {
        this.elements.presetButtons.forEach(btn => {
            const btnRange = btn.dataset.range;
            if (btnRange === activeRange) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });
    }

    /**
     * Update slider position from time range
     */
    _updateSliderFromRange(timeRange) {
        if (!this.state.fullDataRange) return;
        
        let sliderValue;
        if (!timeRange.start) {
            sliderValue = 100; // All data
        } else {
            const totalDuration = this.state.fullDataRange.end.getTime() - this.state.fullDataRange.start.getTime();
            const selectedDuration = timeRange.end.getTime() - timeRange.start.getTime();
            sliderValue = Math.round((selectedDuration / totalDuration) * 100);
        }
        
        this.elements.slider.value = sliderValue;
        this._updateSliderFill(sliderValue);
    }

    /**
     * Update all display elements
     */
    _updateDisplay() {
        this._updateDateDisplay(this.state.actualTimeRange);
        this._updateDurationDisplay(this.state.actualTimeRange);
        this._updateMetricsDisplay();
    }

    /**
     * Update date display
     */
    _updateDateDisplay(timeRange) {
        if (!timeRange) return;
        
        if (timeRange.start) {
            this.elements.startDate.textContent = this._formatDate(timeRange.start);
        } else {
            this.elements.startDate.textContent = 'All Data';
        }
        
        this.elements.endDate.textContent = this._formatDate(timeRange.end);
    }

    /**
     * Update duration display
     */
    _updateDurationDisplay(timeRange) {
        if (!timeRange) return;
        
        let duration;
        if (!timeRange.start) {
            duration = 'All Time';
        } else {
            const durationMs = timeRange.end.getTime() - timeRange.start.getTime();
            duration = this._formatDuration(durationMs);
        }
        
        this.elements.selectedDuration.textContent = duration;
    }

    /**
     * Update metrics display
     */
    _updateMetricsDisplay() {
        // These would typically be updated from API responses
        this.elements.dataPointCount.textContent = this.state.dataPoints.toLocaleString();
        
        // Auto-determine resolution based on range
        const resolution = this._getAutoResolution(this.state.actualTimeRange);
        this.elements.dataResolution.textContent = resolution;
    }

    /**
     * Calculate time range from preset
     */
    _calculateTimeRange(preset) {
        const now = this.state.fullDataRange.end;
        const ranges = {
            '1h': 1 * 60 * 60 * 1000,
            '4h': 4 * 60 * 60 * 1000,
            '1d': 24 * 60 * 60 * 1000,
            '1w': 7 * 24 * 60 * 60 * 1000,
            '1m': 30 * 24 * 60 * 60 * 1000,
            '3m': 90 * 24 * 60 * 60 * 1000,
            '1y': 365 * 24 * 60 * 60 * 1000,
            'all': null
        };
        
        const duration = ranges[preset];
        if (duration === null) {
            return { start: null, end: now };
        }
        
        return {
            start: new Date(now.getTime() - duration),
            end: now
        };
    }

    /**
     * Convert slider value to time range
     */
    _sliderValueToTimeRange(sliderValue) {
        if (!this.state.fullDataRange) return null;
        
        const { start: fullStart, end: fullEnd } = this.state.fullDataRange;
        
        if (sliderValue >= 100) {
            return { start: null, end: fullEnd };
        }
        
        const totalDuration = fullEnd.getTime() - fullStart.getTime();
        const selectedDuration = totalDuration * (sliderValue / 100);
        const selectedStart = new Date(fullEnd.getTime() - selectedDuration);
        
        return { start: selectedStart, end: fullEnd };
    }

    /**
     * Show loading state
     */
    _showLoading() {
        this.state.isLoading = true;
        if (this.elements.loadingIndicator) {
            this.elements.loadingIndicator.style.display = 'flex';
        }
    }

    /**
     * Hide loading state
     */
    _hideLoading() {
        this.state.isLoading = false;
        if (this.elements.loadingIndicator) {
            this.elements.loadingIndicator.style.display = 'none';
        }
    }

    /**
     * Trigger range change event
     */
    _triggerRangeChange() {
        this._showLoading();
        
        const eventData = {
            range: this.state.currentRange,
            timeRange: this.state.actualTimeRange,
            isCustom: this.state.isCustomRange
        };
        
        console.log('📊 Time range changed:', eventData);
        
        // Call the callback
        Promise.resolve(this.handlers.onRangeChange(eventData))
            .then(() => {
                this._hideLoading();
            })
            .catch((error) => {
                console.error('❌ Error handling range change:', error);
                this._hideLoading();
            });
    }

    /**
     * Handle keyboard shortcuts
     */
    _handleKeyboardShortcuts(event) {
        if (event.target.tagName === 'INPUT') return; // Skip if typing in input
        
        const shortcuts = {
            '1': '1h',
            '4': '4h', 
            'd': '1d',
            'w': '1w',
            'm': '1m',
            'y': '1y',
            'a': 'all',
            'r': 'reset',
            'c': 'custom'
        };
        
        const key = event.key.toLowerCase();
        if (shortcuts[key]) {
            event.preventDefault();
            
            if (key === 'r') {
                this._handleReset();
            } else if (key === 'c') {
                this._handleCustomRange();
            } else {
                this._handlePresetClick(shortcuts[key]);
            }
        }
    }

    /**
     * Bookmark current range
     */
    _bookmarkRange() {
        const bookmark = {
            name: `Range ${new Date().toLocaleString()}`,
            range: this.state.currentRange,
            timeRange: this.state.actualTimeRange,
            isCustom: this.state.isCustomRange
        };
        
        // Save to localStorage (in real app, this might be saved to user preferences)
        const bookmarks = JSON.parse(localStorage.getItem('timeRangeBookmarks') || '[]');
        bookmarks.push(bookmark);
        localStorage.setItem('timeRangeBookmarks', JSON.stringify(bookmarks));
        
        console.log('🔖 Range bookmarked:', bookmark);
        
        // Show feedback
        this._showTooltip(this.elements.bookmarkRangeBtn, 'Bookmark saved!');
    }

    /**
     * Show tooltip message
     */
    _showTooltip(element, message) {
        // Simple tooltip implementation
        const tooltip = document.createElement('div');
        tooltip.className = 'tooltip';
        tooltip.textContent = message;
        tooltip.style.cssText = `
            position: absolute;
            background: var(--bg-secondary);
            border: 1px solid var(--surface-border);
            border-radius: var(--radius-md);
            padding: var(--space-2) var(--space-3);
            font-size: var(--text-xs);
            color: var(--text-primary);
            z-index: 1000;
            animation: fadeIn 0.3s ease-out;
        `;
        
        document.body.appendChild(tooltip);
        
        const rect = element.getBoundingClientRect();
        tooltip.style.top = `${rect.top - tooltip.offsetHeight - 10}px`;
        tooltip.style.left = `${rect.left + rect.width/2 - tooltip.offsetWidth/2}px`;
        
        setTimeout(() => {
            document.body.removeChild(tooltip);
        }, 2000);
    }

    /**
     * Get auto resolution based on time range
     */
    _getAutoResolution(timeRange) {
        if (!timeRange.start) return 'Daily';
        
        const durationMs = timeRange.end.getTime() - timeRange.start.getTime();
        const hours = durationMs / (1000 * 60 * 60);
        
        if (hours <= 24) return '5min';
        if (hours <= 168) return 'Hourly'; // 1 week
        if (hours <= 720) return '4-Hour'; // 1 month
        if (hours <= 2160) return 'Daily'; // 3 months
        return 'Weekly';
    }

    /**
     * Format date for display
     */
    _formatDate(date) {
        return date.toLocaleDateString() + ' ' + date.toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
    }

    /**
     * Format duration for display
     */
    _formatDuration(durationMs) {
        const seconds = Math.floor(durationMs / 1000);
        const minutes = Math.floor(seconds / 60);
        const hours = Math.floor(minutes / 60);
        const days = Math.floor(hours / 24);
        
        if (days > 0) return `${days}d`;
        if (hours > 0) return `${hours}h`;
        if (minutes > 0) return `${minutes}m`;
        return `${seconds}s`;
    }

    /**
     * Convert Date to datetime-local input value
     */
    _dateToInputValue(date) {
        const year = date.getFullYear();
        const month = String(date.getMonth() + 1).padStart(2, '0');
        const day = String(date.getDate()).padStart(2, '0');
        const hours = String(date.getHours()).padStart(2, '0');
        const minutes = String(date.getMinutes()).padStart(2, '0');
        
        return `${year}-${month}-${day}T${hours}:${minutes}`;
    }

    /**
     * Throttle function calls
     */
    _throttle(func, limit) {
        let inThrottle;
        return function() {
            const args = arguments;
            const context = this;
            if (!inThrottle) {
                func.apply(context, args);
                inThrottle = true;
                setTimeout(() => inThrottle = false, limit);
            }
        };
    }

    // Public API methods

    /**
     * Set time range programmatically
     */
    setRange(range) {
        if (typeof range === 'string') {
            this._handlePresetClick(range);
        } else if (range.start && range.end) {
            this.state.currentRange = 'custom';
            this.state.isCustomRange = true;
            this.state.actualTimeRange = range;
            this._updatePresetButtons('custom');
            this._updateSliderFromRange(range);
            this._updateDisplay();
            this._triggerRangeChange();
        }
    }

    /**
     * Get current time range
     */
    getRange() {
        return {
            range: this.state.currentRange,
            timeRange: this.state.actualTimeRange,
            isCustom: this.state.isCustomRange
        };
    }

    /**
     * Update data point count (called by dashboard)
     */
    updateDataPoints(count) {
        this.state.dataPoints = count;
        this._updateMetricsDisplay();
    }

    /**
     * Destroy the component
     */
    destroy() {
        // Remove event listeners
        if (this.elements.slider) {
            this.elements.slider.removeEventListener('input', this.handlers.onSliderInput);
        }
        
        document.removeEventListener('keydown', this._handleKeyboardShortcuts);
        
        console.log('🕒 Time Selector destroyed');
    }
}

// Export for module usage
if (typeof module !== 'undefined' && module.exports) {
    module.exports = TimeSelector;
}