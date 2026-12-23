import React from 'react';

interface BadgeProps {
  children: React.ReactNode;
  variant?: 'filled' | 'outline' | 'rounded' | 'muted';
  color?: 'error' | 'warning' | 'success' | 'info' | 'pending' | 'active' | 'disabled' | 'primary' | 'secondary' | 'gray';
  size?: 'sm' | 'md' | 'lg';
  className?: string;
  maxLength?: number;
  showTooltip?: boolean;
  fullWidth?: boolean;
}

// Helper function to map status strings to badge colors
export const getStatusColor = (status: string): 'error' | 'warning' | 'success' | 'info' | 'pending' | 'active' | 'disabled' | 'primary' | 'secondary' | 'gray' => {
  const statusLower = status.toLowerCase();
  
  // Map common status values to appropriate colors
  if (['active', 'enabled', 'online', 'available', 'running'].includes(statusLower)) {
    return 'success';
  }
  if (['inactive', 'disabled', 'offline', 'unavailable', 'stopped'].includes(statusLower)) {
    return 'disabled';
  }
  if (['pending', 'waiting', 'processing', 'loading', 'pending verification', 'verification pending'].includes(statusLower)) {
    return 'pending';
  }
  if (['error', 'failed', 'rejected', 'cancelled'].includes(statusLower)) {
    return 'error';
  }
  if (['warning', 'caution', 'alert'].includes(statusLower)) {
    return 'warning';
  }
  if (['info', 'information', 'notice'].includes(statusLower)) {
    return 'info';
  }
  
  // Default fallback
  return 'primary';
};

const Badge: React.FC<BadgeProps> = ({
  children,
  variant = 'filled',
  color = 'primary',
  size = 'md',
  className = '',
  maxLength,
  showTooltip = true,
  fullWidth = false,
}) => {
  const sizeClasses = {
    sm: 'px-1.5 py-0.5 text-xs',
    md: 'px-2 py-1 text-xs',
    lg: 'px-3 py-1.5 text-sm',
  };

  // Convert children to string for text processing
  const textContent = typeof children === 'string' ? children : String(children);
  
  // Truncate text if maxLength is provided and text exceeds it
  const shouldTruncate = maxLength && textContent.length > maxLength;
  const displayText = shouldTruncate ? textContent.substring(0, maxLength) + '...' : textContent;
  
  // Determine if tooltip should be shown
  const shouldShowTooltip = showTooltip && shouldTruncate;

  const getColorClasses = () => {
    const colorMap = {
      error: {
        filled: 'bg-red-100 text-red-800 dark:bg-red-900/20 dark:text-red-400',
        outline: 'border border-red-300 text-red-700 dark:border-red-700 dark:text-red-400',
        rounded: 'bg-red-500 text-white',
        muted: 'bg-red-50 text-red-700 dark:bg-red-900/10 dark:text-red-300',
      },
      warning: {
        filled: 'bg-yellow-100 text-yellow-800 dark:bg-yellow-900/20 dark:text-yellow-400',
        outline: 'border border-yellow-300 text-yellow-700 dark:border-yellow-700 dark:text-yellow-400',
        rounded: 'bg-yellow-500 text-white',
        muted: 'bg-yellow-50 text-yellow-700 dark:bg-yellow-900/10 dark:text-yellow-300',
      },
      success: {
        filled: 'bg-green-100 text-green-800 dark:bg-green-900/20 dark:text-green-400',
        outline: 'border border-green-300 text-green-700 dark:border-green-700 dark:text-green-400',
        rounded: 'bg-green-500 text-white',
        muted: 'bg-green-50 text-green-700 dark:bg-green-900/10 dark:text-green-300',
      },
      info: {
        filled: 'bg-blue-100 text-blue-800 dark:bg-blue-900/20 dark:text-blue-400',
        outline: 'border border-blue-300 text-blue-700 dark:border-blue-700 dark:text-blue-400',
        rounded: 'bg-blue-500 text-white',
        muted: 'bg-blue-50 text-blue-700 dark:bg-blue-900/10 dark:text-blue-300',
      },
      pending: {
        filled: 'bg-orange-100 text-orange-800 dark:bg-orange-900/20 dark:text-orange-400',
        outline: 'border border-orange-300 text-orange-700 dark:border-orange-700 dark:text-orange-400',
        rounded: 'bg-orange-500 text-white',
        muted: 'bg-orange-50 text-orange-700 dark:bg-orange-900/10 dark:text-orange-300',
      },
      active: {
        filled: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/20 dark:text-emerald-400',
        outline: 'border border-emerald-300 text-emerald-700 dark:border-emerald-700 dark:text-emerald-400',
        rounded: 'bg-emerald-500 text-white',
        muted: 'bg-emerald-50 text-emerald-700 dark:bg-emerald-900/10 dark:text-emerald-300',
      },
      disabled: {
        filled: 'bg-gray-100 text-gray-500 dark:bg-gray-800 dark:text-gray-400',
        outline: 'border border-gray-300 text-gray-500 dark:border-gray-600 dark:text-gray-400',
        rounded: 'bg-gray-500 text-white',
        muted: 'bg-gray-50 text-gray-600 dark:bg-gray-800/50 dark:text-gray-300',
      },
      primary: {
        filled: 'bg-primary-100 text-primary-800 dark:bg-primary-900/20 dark:text-primary-400',
        outline: 'border border-primary-300 text-primary-700 dark:border-primary-700 dark:text-primary-400',
        rounded: 'bg-primary text-white',
        muted: 'bg-primary-50 text-primary-700 dark:bg-primary-900/10 dark:text-primary-300',
      },
      secondary: {
        filled: 'bg-secondary-100 text-secondary-800 dark:bg-secondary-900/20 dark:text-secondary-400',
        outline: 'border border-secondary-300 text-secondary-700 dark:border-secondary-700 dark:text-secondary-400',
        rounded: 'bg-secondary text-white',
        muted: 'bg-secondary-50 text-secondary-700 dark:bg-secondary-900/10 dark:text-secondary-300',
      },
      gray: {
        filled: 'bg-gray-100 text-gray-800 dark:bg-gray-800 dark:text-gray-200',
        outline: 'border border-gray-300 text-gray-700 dark:border-gray-600 dark:text-gray-300',
        rounded: 'bg-gray-500 text-white',
        muted: 'bg-gray-50 text-gray-600 dark:bg-gray-800/50 dark:text-gray-300',
      },
    };

    // Ensure color exists in colorMap, fallback to primary
    const validColor = colorMap[color] ? color : 'primary';
    return colorMap[validColor][variant];
  };

  const getRoundedClasses = () => {
    switch (variant) {
      case 'rounded':
        return 'rounded-full';
      case 'outline':
        return 'rounded-md';
      case 'muted':
        return 'rounded-lg';
      default:
        return 'rounded-lg';
    }
  };

  return (
    <span
      className={`
        inline-flex items-center font-medium text-center
        ${sizeClasses[size]}
        ${getColorClasses()}
        ${getRoundedClasses()}
        ${className}
        ${shouldShowTooltip ? 'cursor-help' : ''}
        ${fullWidth ? 'w-full justify-center' : ''}
      `.trim()}
      title={shouldShowTooltip ? textContent : undefined}
    >
      {displayText}
    </span>
  );
};

export default Badge;
