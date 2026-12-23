import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';

export interface ToggleButtonOption {
  value: string;
  label: string;
}

interface ToggleButtonGroupProps {
  options: ToggleButtonOption[];
  value: string;
  onChange: (value: any) => void;
  className?: string;
  /** `primary-soft` tints the active pill instead of filling it, for use inside panels
   *  where a solid pill would outweigh the surrounding content. `surface` is a plain white
   *  active pill with a soft shadow. */
  activeGradient?: 'primary' | 'primary-soft' | 'secondary' | 'gradient' | 'custom' | 'surface';
  customGradient?: string;
  size?: 'sm' | 'md' | 'lg';
  truncateLabels?: boolean;
}

const ToggleButtonGroup: React.FC<ToggleButtonGroupProps> = ({
  options,
  value,
  onChange,
  className = '',
  activeGradient = 'gradient',
  customGradient,
  size = 'sm',
  truncateLabels = false
}) => {
  const activeIndex = useMemo(() => {
    return options.findIndex(opt => opt.value === value);
  }, [options, value]);

  const isSoft = activeGradient === 'primary-soft';
  const isSurface = activeGradient === 'surface';

  const getGradientClasses = () => {
    switch (activeGradient) {
      case 'primary':
        return 'from-primary to-primary';
      case 'primary-soft':
        return 'from-[var(--primary-20)] to-[var(--primary-20)]';
      case 'secondary':
        return 'from-secondary to-secondary';
      case 'gradient':
        return 'from-gradient-from to-gradient-to';
      case 'custom':
        return customGradient || 'from-purple-500 to-sky-500';
      case 'surface':
        return '';
      default:
        return 'from-gradient-from to-gradient-to';
    }
  };

  const getSizeClasses = () => {
    switch (size) {
      case 'sm':
        return 'text-xs px-3 py-1.5';
      case 'md':
        return 'text-sm px-6 py-2';
      case 'lg':
        return 'text-base px-8 py-2.5';
      default:
        return 'text-xs px-3 py-1.5';
    }
  };

  const containerRef = useRef<HTMLDivElement>(null);
  const buttonRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const [indicator, setIndicator] = useState<{ left: number; width: number } | null>(null);

  // Measure the active button rather than assuming every option is an equal slice: labels of
  // differing length (and `whitespace-nowrap`) make the buttons uneven, which used to leave the
  // pill offset from its text.
  const measure = useCallback(() => {
    const container = containerRef.current;
    const button = buttonRefs.current[activeIndex];
    if (activeIndex === -1 || !container || !button) {
      setIndicator(null);
      return;
    }
    const left = button.offsetLeft;
    const width = Math.min(button.offsetWidth, Math.max(0, container.clientWidth - left));
    setIndicator({ left, width });
  }, [activeIndex]);

  useLayoutEffect(measure, [measure, options, size]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    observer.observe(container);
    return () => observer.disconnect();
  }, [measure]);

  return (
    <div
      ref={containerRef}
      className={`relative flex min-w-0 max-w-full overflow-hidden ${isSoft ? 'bg-gray-50 dark:bg-gray-800/60' : 'bg-gray-100 dark:bg-gray-800'} rounded-full p-1 select-none ${className}`}
    >
      {/* Sliding background indicator */}
      {indicator && (
        <div
          className={`absolute top-1 bottom-1 rounded-full transition-all duration-200 ease-out z-0 ${
            isSurface
              ? 'bg-white shadow-sm dark:bg-gray-800'
              : `bg-gradient-to-r ${getGradientClasses()} ${isSoft ? '' : 'shadow-sm'}`
          }`}
          style={{ left: `${indicator.left}px`, width: `${indicator.width}px` }}
        />
      )}

      {options.map((option, index) => {
        const isActive = value === option.value;

        return (
          <button
            key={option.value}
            ref={(el) => { buttonRefs.current[index] = el; }}
            type="button"
            onClick={() => onChange(option.value)}
            title={option.label}
            className={`relative min-w-0 flex-1 truncate rounded-full font-semibold transition-colors duration-200 text-center z-10 ${getSizeClasses()} ${
              isActive
                ? isSoft || isSurface ? 'text-primary' : 'text-white'
                : 'text-gray-600 dark:text-gray-400 hover:text-gray-800 dark:hover:text-white'
            }`}
          >
            {truncateLabels ? <span className="block truncate">{option.label}</span> : option.label}
          </button>
        );
      })}
    </div>
  );
};

export default ToggleButtonGroup;
