import React from 'react';
import { Link } from 'react-router-dom';
import { Card } from '@/components/presentation';

const NotFoundPage: React.FC = () => (
  <Card>
    <div className="space-y-2 text-sm text-gray-700">
      <p className="text-base font-bold text-gray-900">Page not found</p>
      <p>There is nothing at this address.</p>
      <Link to="/" className="font-semibold text-primary hover:underline">
        Go to the home page
      </Link>
    </div>
  </Card>
);

export default NotFoundPage;
