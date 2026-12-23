/**
 * Global toast utility functions
 * Can be called from anywhere in the application without React context
 */

// Global toast function reference - will be set by ToastProvider
let globalShowToast: ((message: string, type?: 'warning' | 'warn' | 'error' | 'success' | 'info', duration?: number, closable?: boolean) => string) | null = null;

/**
 * Sets the global toast function (called by ToastProvider)
 * @internal
 */
export const setGlobalToast = (showToastFn: (message: string, type?: 'warning' | 'warn' | 'error' | 'success' | 'info', duration?: number, closable?: boolean) => string) => {
  globalShowToast = showToastFn;
};

/**
 * Shows a toast notification from anywhere in the application
 * 
 * @param message - The message to display
 * @param type - The type of toast: 'info', 'warn'/'warning', 'error', or 'success'
 * @param duration - How long to show the toast in milliseconds (0 = don't auto-close)
 * @param closable - Whether to show the close button (default: true)
 * @returns The toast ID, or null if toast system is not initialized
 * 
 * @example
 * ```ts
 * import { showToast } from '@/shared/utils/toastUtils';
 * 
 * // Simple usage
 * showToast('Operation successful!', 'success');
 * 
 * // With all options
 * showToast('Please review this', 'warn', 5000, true);
 * 
 * // Non-closable toast
 * showToast('Processing...', 'info', 0, false);
 * ```
 */
export const showToast = (
  message: string,
  type: 'warning' | 'warn' | 'error' | 'success' | 'info' = 'info',
  duration: number = 3000,
  closable: boolean = true
): string | null => {
  if (!globalShowToast) {
    console.warn('Toast system not initialized. Make sure ToastProvider is mounted.');
    return null;
  }
  return globalShowToast(message, type, duration, closable);
};

/**
 * Convenience functions for different toast types
 */
export const toast = {
  /**
   * Show an info toast
   */
  info: (message: string, duration?: number, closable?: boolean) => 
    showToast(message, 'info', duration, closable),
  
  /**
   * Show a warning toast
   */
  warn: (message: string, duration?: number, closable?: boolean) => 
    showToast(message, 'warn', duration, closable),
  
  /**
   * Show a warning toast (alias for warn)
   */
  warning: (message: string, duration?: number, closable?: boolean) => 
    showToast(message, 'warning', duration, closable),
  
  /**
   * Show an error toast
   */
  error: (message: string, duration?: number, closable?: boolean) => 
    showToast(message, 'error', duration, closable),
  
  /**
   * Show a success toast
   */
  success: (message: string, duration?: number, closable?: boolean) => 
    showToast(message, 'success', duration, closable),
};

