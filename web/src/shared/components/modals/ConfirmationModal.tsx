import type { ReactNode } from 'react';
import { AlertTriangle, Info, Loader2 } from 'lucide-react';
import { Button } from '@/shared/components/themeComponents';

interface ConfirmationModalProps {
    isOpen: boolean;
    onClose: () => void;
    onConfirm: () => void;
    title: string;
    message: ReactNode;
    confirmText?: string;
    confirmDisabled?: boolean;
    cancelText?: string;
    type?: 'danger' | 'warning' | 'info';
    loading?: boolean;
    loadingText?: string;
    showCancel?: boolean;
    /** Wider, scrollable layout for confirmations with configuration choices. */
    size?: 'md' | 'lg';
    /** Optional extra content rendered below the message (e.g. an inline choice). */
    children?: ReactNode;
    /** Optional control shown at the right of the title row (e.g. a close button). */
    headerAction?: ReactNode;
}

const ConfirmationModal = ({
    isOpen,
    onClose,
    onConfirm,
    title,
    message,
    confirmText = 'Confirm',
    confirmDisabled = false,
    cancelText = 'Cancel',
    type = 'danger',
    loading = false,
    loadingText = 'Deleting...',
    showCancel = true,
    size = 'md',
    children,
    headerAction
}: ConfirmationModalProps) => {
    if (!isOpen) return null;

    const getTypeStyles = () => {
        switch (type) {
            case 'danger':
                return {
                    icon: <AlertTriangle className="h-6 w-6 text-red-600 dark:text-red-400" />,
                    iconBg: 'bg-red-50 dark:bg-red-900/30',
                    confirmVariant: 'danger' as const,
                };
            case 'warning':
                return {
                    icon: <AlertTriangle className="h-6 w-6 text-amber-600 dark:text-amber-400" />,
                    iconBg: 'bg-amber-50 dark:bg-amber-900/30',
                    confirmVariant: 'warning' as const,
                };
            case 'info':
                return {
                    icon: <Info className="h-6 w-6 text-primary" />,
                    iconBg: 'bg-primary/10 dark:bg-primary/20',
                    confirmVariant: 'primary' as const,
                };
            default:
                return {
                    icon: <AlertTriangle className="h-6 w-6 text-red-600 dark:text-red-400" />,
                    iconBg: 'bg-red-50 dark:bg-red-900/30',
                    confirmVariant: 'danger' as const,
                };
        }
    };

    const { icon, iconBg, confirmVariant } = getTypeStyles();

    return (
        <div className="fixed inset-0 z-[10000] flex items-center justify-center bg-black/50 p-4">
            <div
                className={`relative mx-4 w-full rounded-2xl border border-gray-200 bg-white p-6 shadow-xl dark:border-gray-700 dark:bg-gray-800 ${size === 'lg' ? 'max-w-2xl max-h-[calc(100dvh-2rem)] overflow-y-auto' : 'max-w-md'}`}
                role="dialog"
                aria-modal="true"
                aria-labelledby="confirmation-modal-title"
            >
                <div className="flex items-start justify-between gap-3">
                    <h3
                        id="confirmation-modal-title"
                        className="min-w-0 text-lg font-semibold text-gray-900 dark:text-white"
                    >
                        {title}
                    </h3>
                    {headerAction}
                </div>

                <div className="mt-4 flex items-start gap-3">
                    <div className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-full ${iconBg}`}>
                        {icon}
                    </div>
                    <p className="flex-1 min-w-0 pt-1 text-sm leading-relaxed text-gray-600 dark:text-gray-300 break-words">
                        {message}
                    </p>
                </div>

                {children ? <div className="mt-4">{children}</div> : null}

                <div className="mt-6 flex justify-end gap-3">
                    {showCancel && (
                        <Button
                            onClick={onClose}
                            className="dark:!bg-gray-800 dark:!text-gray-100 dark:!border-gray-600"
                            disabled={loading}
                            variant="outline"
                            size="sm"
                            borderRadius="lg"
                        >
                            {cancelText}
                        </Button>
                    )}
                    <Button
                        onClick={onConfirm}
                        disabled={loading || confirmDisabled}
                        variant={confirmVariant}
                        size="sm"
                        borderRadius="lg"
                        icon={loading ? Loader2 : undefined}
                        iconPosition="left"
                        className={loading ? 'cursor-wait' : ''}
                    >
                        {loading ? loadingText : confirmText}
                    </Button>
                </div>
            </div>
        </div>
    );
};

export default ConfirmationModal;
