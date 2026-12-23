import React from 'react';

export interface RadioOption {
  value: string | number;
  label: string;
  disabled?: boolean;
}

export interface RadioButtonProps {
  label?: string;
  options: RadioOption[];
  value: string | number | '';
  onChange: (value: string | number | '') => void;
  required?: boolean;
  disabled?: boolean;
  error?: string;
  className?: string;
  orientation?: 'horizontal' | 'vertical';
  size?: 'sm' | 'md' | 'lg';
}

const RadioButton: React.FC<RadioButtonProps> = ({
  label,
  options,
  value,
  onChange,
  required = false,
  disabled = false,
  error,
  className = '',
  orientation = 'vertical',
  size = 'md',
}) => {
  const sizeClasses = {
    sm: 'text-sm',
    md: 'text-base',
    lg: 'text-lg',
  };

  const radioSizeClasses = {
    sm: 'h-3 w-3',
    md: 'h-4 w-4',
    lg: 'h-5 w-5',
  };

  return (
    <div className={`space-y-2 ${className}`}>
      {label && (
        <label className={`block text-sm font-medium ${
          disabled ? 'text-gray-400' : 'text-gray-700'
        }`}>
          {label}
          {required && <span className="text-red-500 ml-1">*</span>}
        </label>
      )}
      <div className={orientation === 'horizontal' ? 'flex flex-wrap items-center gap-4' : 'space-y-2'}>
        {options.map((option) => (
          <label
            key={option.value}
            className={`
              flex items-center cursor-pointer
              ${option.disabled || disabled ? 'cursor-not-allowed opacity-50' : ''}
              ${sizeClasses[size]}
            `}
          >
            <input
              type="radio"
              value={option.value}
              checked={value === option.value}
              onChange={(e) => onChange(e.target.value)}
              disabled={option.disabled || disabled}
              required={required}
              className={`
                ${radioSizeClasses[size]} text-blue-600 focus:ring-blue-500 border-gray-300
                ${option.disabled || disabled ? 'cursor-not-allowed' : 'cursor-pointer'}
              `}
            />
            <span className={`ml-2 ${
              option.disabled || disabled ? 'text-gray-400' : 'text-gray-700'
            }`}>{option.label}</span>
          </label>
        ))}
      </div>
      {error && (
        <p className="text-sm text-red-600">{error}</p>
      )}
    </div>
  );
};

export default RadioButton;
