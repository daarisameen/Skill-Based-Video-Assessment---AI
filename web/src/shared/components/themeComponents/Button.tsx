// ignore whole file for typescript errors
/* eslint-disable */
import React from "react";
import { LucideIcon } from "lucide-react";

interface ButtonProps {
  children?: React.ReactNode;
  onClick?: (e: React.MouseEvent<HTMLButtonElement>) => void;
  icon?: LucideIcon | React.ReactElement;
  className?: string;
  disabled?: boolean;
  type?: "button" | "submit" | "reset";
  size?: "sm" | "md" | "lg" | "xs";
  iconPosition?: "left" | "right";
  borderRadius?: "none" | "sm" | "md" | "lg" | "xl" | "full";
  variant?: "primary" | "secondary" | "outline-primary" | "outline" | "outline-secondary" | "gradient" | "outline-gradient" | "breadcrumb" | "link-primary" | "danger" | "outline-danger" | "warning" ;
  style?: React.CSSProperties;
  textAlign?: "left" | "center" | "right";
  title?: string;
  "aria-pressed"?: React.AriaAttributes["aria-pressed"];
  role?: React.AriaRole;
  "aria-checked"?: React.AriaAttributes["aria-checked"];
  "aria-label"?: string;
  "aria-expanded"?: React.AriaAttributes["aria-expanded"];
  "aria-controls"?: string;
}

const Button: React.FC<ButtonProps> = ({
  children,
  onClick,
  icon: Icon,
  className = "",
  disabled = false,
  type = "button",
  size = "md",
  iconPosition = "right",
  borderRadius = "full",
  variant = "primary",
  style = {},
  textAlign = "center",
  title,
  "aria-pressed": ariaPressed,
  role,
  "aria-checked": ariaChecked,
  "aria-label": ariaLabel,
  "aria-expanded": ariaExpanded,
  "aria-controls": ariaControls,
}) => {
  
  const sizeClasses = {
    sm: "px-3 py-1.5 text-sm",
    md: "px-4 py-2 text-base",
    lg: "px-6 py-3 text-lg",
    xs: "px-2 py-1 text-xs",
  };

  const iconSizeClasses = {
    sm: "h-4 w-4",
    md: "h-5 w-5",
    lg: "h-6 w-6",
    xs: "h-3 w-3",
  };

  const borderRadiusClasses = {
    none: "rounded-none",
    sm: "rounded-sm",
    md: "rounded-md",
    lg: "rounded-lg",
    xl: "rounded-xl",
    full: "rounded-full",
  };

  const textAlignClasses = {
    left: "text-left",
    center: "text-center",
    right: "text-right",
  };

  const getVariantStyles = () => {
    switch (variant) {
      case "primary":
        return {
          background: "var(--primary)",
          color: "white",
        };
      
      case "secondary":
        return {
          background: "var(--secondary)",
          color: "white",
        };
      
      case "outline-primary":
        return {
          background: "transparent",
          border: `1px solid var(--primary)`,
          color: "var(--primary)",
        };
      case "outline":
        return {
          background: "transparent",
          border: `1px solid #999`,
          color: "#666",
          hover: {
            background: "#666",
            color: "white",
          },
        };
      
      case "outline-secondary":
        return {
          background: "transparent",
          border: `2px solid var(--secondary)`,
          color: "var(--secondary)",
        };
      
      case "gradient":
        return {
          background: `linear-gradient(to right, var(--gradient-from), var(--gradient-to))`,
          color: "white",
        };
      
      case "outline-gradient":
        return {
          background: "transparent",
          border: `2px solid transparent`,
          backgroundImage: `linear-gradient(white, white), linear-gradient(to right, var(--gradient-from), var(--gradient-to))`,
          backgroundOrigin: "border-box",
          backgroundClip: "content-box, border-box",
          color: "var(--gradient-from)",
        };
      
      case "breadcrumb":
        return {
          background: "transparent",
          border: "none",
          color: "inherit",
          padding: "0",
          fontSize: "inherit",
          fontWeight: "inherit",
          textDecoration: "none",
          transition: "all 0.2s ease-in-out",
          hover: {
            color: "var(--primary)",
            textDecoration: "underline",
            textUnderlineOffset: "2px",
          },
        };
      case "link-primary":
        return {
          background: "transparent",
          border: "none",
          color: "var(--primary)",
          padding: "0",
          fontSize: "inherit",
          fontWeight: "500",
          textDecoration: "none",
          transition: "all 0.2s ease-in-out",
          hover: {
            color: "var(--secondary)",
            textDecoration: "underline",
            textUnderlineOffset: "2px",
            transform: "translateY(-1px)",
          },
        };

      case "danger":
        return {
          background: "#dc2626",
          color: "white",
        };

      case "outline-danger":
        return {
          background: "transparent",
          border: "2px solid #f87171",
          color: "#dc2626",
        };

      case "warning":
        return {
          background: "#d97706",
          color: "white",
        };
      
      default:
        return {
          background: "var(--primary)",
          color: "white",
        };
    }
  };

  return (
    <button
      type={type}
      className={`
        ${variant === 'breadcrumb' ? 'inline' : variant === 'link-primary' ? 'inline-flex items-center gap-1' : 'flex items-center gap-2'}
        ${variant === 'breadcrumb' ? '' : sizeClasses[size]}
        ${variant === 'breadcrumb' || variant === 'link-primary' ? '' : borderRadiusClasses[borderRadius]}
        ${textAlignClasses[textAlign]}
        ${variant === 'gradient' ? 'shadow-sm hover:shadow-lg hover:-translate-y-0.5 active:translate-y-0 active:shadow-sm' : variant === 'breadcrumb' || variant === 'link-primary' ? '' : variant === 'outline-primary' || variant === 'outline-gradient' ? 'shadow-none hover:bg-primary-50' : variant === 'outline-danger' ? 'shadow-none hover:bg-red-50' : 'shadow hover:brightness-110'}
        ${variant !== 'breadcrumb' && variant !== 'link-primary' ? 'hover:scale-[1.02] active:scale-[0.97] transition-all duration-200 ease-out active:duration-75' : ''}
        ${variant !== 'breadcrumb' && variant !== 'link-primary' ? 'disabled:hover:scale-100 disabled:active:scale-100 disabled:translate-y-0' : ''}
        ${variant === 'breadcrumb' || variant === 'link-primary' ? 'hover:text-primary cursor-pointer hover:underline hover:underline-offset-2' : ''}
        ${variant === 'link-primary' ? 'hover:text-secondary' : ''}
        disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:brightness-100 disabled:hover:shadow-none disabled:hover:bg-transparent
        ${className}
      `.trim()}
      style={{ ...getVariantStyles(), ...style }}
      onClick={(e) => onClick?.(e)}
      disabled={disabled}
      title={title}
      aria-pressed={ariaPressed}
      role={role}
      aria-checked={ariaChecked}
      aria-label={ariaLabel}
      aria-expanded={ariaExpanded}
      aria-controls={ariaControls}
    >
      {Icon && iconPosition === "left" && (
        <div className="flex items-center">
          {typeof Icon === 'function' ? (
            <Icon className={`${iconSizeClasses[size]} text-current `} />
          ) : React.isValidElement(Icon) ? (
            React.cloneElement(Icon as React.ReactElement<any>, {
              className: `${iconSizeClasses[size]} text-current ${(Icon as React.ReactElement<any>).props?.className || ''}`.trim()
            })
            // @ts-ignore
          ) : typeof Icon === 'object' && Icon.$$typeof ? (
            // @ts-ignore
            <Icon className={`${iconSizeClasses[size]} text-current `} />
          ) : (
            <span className={`${iconSizeClasses[size]} text-current `}>{Icon}</span>
          )}
        </div>
      )}
      {variant === 'breadcrumb' ? children : variant === 'link-primary' ? children : <span className="flex-1">{children}</span>}
      {Icon && iconPosition === "right" && (
        <div className="flex items-center">
          {typeof Icon === 'function' ? (
            <Icon className={`${iconSizeClasses[size]} text-current `} />
          ) : React.isValidElement(Icon) ? (
            React.cloneElement(Icon as React.ReactElement<any>, {
              className: `${iconSizeClasses[size]} text-current ${(Icon as React.ReactElement<any>).props?.className || ''}`.trim()
            })
            // @ts-ignore
          ) : typeof Icon === 'object' && Icon.$$typeof ? (
            // @ts-ignore
            <Icon className={`${iconSizeClasses[size]} text-current `} />
          ) : (
            <span className={`${iconSizeClasses[size]} text-current `}>{Icon}</span>
          )}
        </div>
      )}
    </button>
  );
};

export default Button;
